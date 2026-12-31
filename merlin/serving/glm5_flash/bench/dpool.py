"""glm-agentx-uc-c32 plan 11: on-device probe of the P/D decode-only replica (profile AGENTX_UC_C32_D, decode_layout
"pd_decode"): one 32-rank replica (TP8 x DP4 x EP32) running MTP k = 3 verify iterations at 16 / 24 / 32 rows per DP
group over the 8-bucket 131,072-step verify ladder (131,072 .. 1,048,576), and its free HBM with the 90-page arena.

    python -m merlin.serving.glm5_flash.bench.dpool --out DIR        (32 cores: NEURON_RT_VISIBLE_CORES)

Every rank runs in a fresh temp working directory (neuronx-cc writes its log there) with the service's rank environment
(GLM_PROFILE=AGENTX_UC_C32_D, GLM_MTP=3) and its own log DIR/dpool_rNN.log, and in order:
  1. builds the engine (`worker.build_engine`, pools deferred) and runs its startup self-test (`selftest.device_cases`:
     the decode-only replica's verify-path list, the plan's two first: the KDA quad chain at B 32 and the row-chunked
     CP select at B 32 x Pl 32768 against the torch select, bitwise; a mismatch or an error logs both and exits
     non-zero, as the service does);
  2. allocates the request pools (`Engine.alloc_pools`: the 90-page arena, 33 KDA slots, no snapshot pool);
  3. warms the 24 verify shapes (`settings.warm_shapes`; pass 0 = compile / load: one synthetic full-width iteration),
     the plan's go-line shapes first;
  4. warms the pipelined bucket transitions B0 -> B1 < B0 (their prep regions) at the top loaded bucket, so every
     compile and load comes before the timed phase;
  5. times every shape, in the same order: pass 1 (one fresh iteration, launch to read), then one fresh iteration and
     ITERS = 20 pipelined ones, each launched from the previous one's device outputs before that one is read, with the
     served loop's per-iteration gloo exchange (`worker.serve_spec`'s order); synthetic acceptance a = 2 (3 tokens per
     block and iteration), rows from bucket - 72 so every iteration stays in its bucket; full width (every block live)
     in two forms: "warm" (the warm-up's and the plan's basis: every block on scratch slot 0, arena base 0) and "slots"
     (block i in request slot i + 1 with its KDA ring slots and arena base i x 3 stripes: the served addressing);
  6. measures its free HBM (allocate until refused: 256 / 64 / 16 MiB) with everything loaded.
Rank 0 decides every skip (broadcast): no new shape load past --warm-end-s, no new timed case past --time-end-s (seconds
from the launcher's start), so a slow cold compile cannot leave the job without a table.
Host noise: the job's processes stay off the agents' CPU cap (25-28, 121-124); a sampler logs the host's /proc/stat busy
(user + nice + system + steal), the cap CPUs' busy, the context switches and the job cgroup's cpu.stat usage every
SAMPLE_S (DIR/hostload.tsv), and a second sampler the same every whole second (DIR/hostload_1s.tsv). Outside load =
host busy - job. The quiet protocol (lead, 12-20 11:20Z): before each timed case rank 0 WAITS until the wall clock is
past --not-before (the quiet window's start) and the pre-window sample -- the outside load over the 1 s sampler's
seconds with the job idle (from GATE_SETTLE_S after the previous window, the last --gate-poll-s at most, at least
GATE_IDLE_S of them) -- is <= --valid-cores, polling every --gate-poll-s and saying so every minute, until --gate-end-s
(default: --time-end-s - 1200 s; past it the cases are timed as they come and judged by the same line, so a late job
still keeps a table). Validity (the campaign's 12-20 13:08Z ruling: in-window readings over sub-second windows or with
the job's own CPUs busy are noise): a window is VALID when its pre-window sample (job idle) and the 1 s sampler's
covering seconds of the window (no second missing) both show outside <= --valid-cores; the 0.2 s in-window reading is
kept beside them, not governing. An invalid case is timed once more (gated again). Rank 0's phase lines (tag ECHO_TAG:
self-test, each shape load, the gate's waits, the timed phase) are echoed to the job's output, so
`vibesys-cli logs <job> --follow` shows when the job waits for its quiet window.
Writes DIR/dpool.json and prints each shape against the plan's go / kill lines (`GO`, `KILL`, `FREE_HBM_GO_GIB`).
With GLM_SERVICE_TEST_STUB=1 (CPU stub engine, a few ranks): the plumbing only (warm form, no HBM)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

MOD = "merlin.serving.glm5_flash.bench.dpool"
ROOT = str(Path(__file__).resolve().parents[4])
PROFILE = "AGENTX_UC_C32_D"
CAP_CPUS = frozenset((25, 26, 27, 28, 121, 122, 123, 124))  # the agents' CPU cap: the job's processes stay off it
ITERS = 20  # pipelined iterations per timed case (after one fresh iteration)
ACCEPT = 2  # synthetic acceptance per block: positions + 3 per iteration
START_BACK = 72  # a timed case's first rows at bucket - 72: (1 + ITERS) x 3 positions + 4 rows stay inside the bucket
REQ_STRIPES = 3  # the "slots" form: block i's arena base = i x 3 stripes (8 blocks: the 1M extents end at page 85 < 90)
FORMS = ("warm", "slots")
SAMPLE_S = 0.2
COVER_MIN = 0.9  # a timed window's sample coverage below this is INVALID
GATE_POLL_S = 10.0  # the quiet protocol: the timed loop polls the outside load (over the last 10 s) every 10 s
GATE_LOG_S = 60.0  # ... and says so every minute while it waits (the watchdog's progress and the job's output)
GATE_RESERVE_S = 1200.0  # the default --gate-end-s: this long before --time-end-s (48 cases at ~3 s, re-times included)
GATE_SETTLE_S = 1.0  # the pre-window sample starts this long after the previous window ended (the ranks' tails) ...
GATE_IDLE_S = 3.0  # ... and spans at least this many seconds of the 1 s sampler, the job idle
ECHO_TAG = "[job]"  # rank 0's log lines with this tag are echoed to the job's output by the launcher
# j16 (the AGENTX_UC_C32 hour): the slowest first-pass shape load was the prefill 512 x 1M pass 0, 184.2 s; the watchdog
# stops a run whose ranks print nothing for 3x that while no neuronx-cc runs (a live compile counts as progress, unless
# one compile process runs longer than COMPILE_MAX_S: a hung compiler)
STALL_S = 600.0
COMPILE_MAX_S = 2400.0
# the plan's frozen lines (pipelined full-width iterations, ms; the "warm" form's median of the ITERS intervals)
GO = {(16, 131072): 58.0, (16, 393216): 64.0, (16, 786432): 72.0, (16, 1048576): 77.0, (24, 786432): 90.0,
      (32, 786432): 105.0, (32, 1048576): 116.0}
KILL = {(16, 786432): 76.0}
FREE_HBM_GO_GIB = 0.3
PLAN_PAGE_BYTES = 26.7e6  # the plan's arena page per rank (all DSA layers): spare pages = free / page
# load and timing order: the kill line's and the go lines' shapes first (the deadlines drop shapes from the end)
FIRST = ((16, 786432), (16, 1048576), (32, 1048576), (32, 786432), (24, 786432), (16, 393216), (16, 131072))
T0 = time.time()


def shape_order(shapes) -> list:
    """The verify shapes in load / timing order: FIRST, then the rest by bucket (largest first), then rows."""
    rank = {bc: i for i, bc in enumerate(FIRST)}
    return sorted(shapes, key=lambda s: (rank.get((s[1], s[2]), len(FIRST)), -s[2], s[1]))


# ------------------------------------------------------------------------------------------------ host load (pure)


def read_hostload(path: Path, tail_bytes: int = 0) -> tuple[int, list[tuple]]:
    """The sampler's log -> (USER_HZ, [(t_wall, host busy ticks, job usage usec, cap busy ticks, context switches)]);
    tail_bytes > 0: its last bytes only."""
    hz, rows = 100, []
    try:
        with open(path, "rb") as fh:
            cut = False
            if tail_bytes:
                fh.seek(0, 2)
                cut = fh.tell() > tail_bytes
                fh.seek(max(0, fh.tell() - tail_bytes))
            data = fh.read().decode(errors="replace").splitlines()[1 if cut else 0:]  # (a cut first line: dropped)
    except OSError:
        return hz, rows
    for ln in data:
        if ln.startswith("#"):
            for part in ln.split():
                if part.startswith("hz="):
                    hz = int(part[3:])
            continue
        p = ln.split()
        if len(p) == 5:
            try:
                rows.append((float(p[0]), int(p[1]), int(p[2]), int(p[3]), int(p[4])))
            except ValueError:
                continue
    return hz, rows


def window_load(rows, hz: int, t0: float, t1: float, period: float = SAMPLE_S) -> dict | None:
    """Load over the window [t0, t1] (between the samples bracketing it), in cores: host (/proc/stat user + nice +
    system + steal), the job's cgroup, outside = host - job (None when the job's usage is unknown), the cap CPUs; the
    context switches per second; coverage = samples inside the window x the sampler's period / its length (<= 1). None
    without two samples."""
    if len(rows) < 2 or t1 <= t0:
        return None
    a = max((r for r in rows if r[0] <= t0), default=rows[0], key=lambda r: r[0])
    b = min((r for r in rows if r[0] >= t1), default=rows[-1], key=lambda r: r[0])
    dt = b[0] - a[0]
    if dt <= 0:
        return None
    host = (b[1] - a[1]) / hz / dt
    job = (b[2] - a[2]) / 1e6 / dt if a[2] >= 0 and b[2] >= 0 else None
    inside = sum(1 for r in rows if t0 <= r[0] <= t1)
    return dict(host_cores=round(host, 3), job_cores=None if job is None else round(job, 3),
                outside_cores=None if job is None else round(host - job, 3), cap_cores=round((b[3] - a[3]) / hz / dt, 3),
                cs_per_s=round((b[4] - a[4]) / dt), span_s=round(dt, 2),
                coverage=round(min(1.0, inside * period / (t1 - t0)), 3))


def window_valid(w: dict | None, valid_cores: float) -> bool:
    """The frozen validity line: the window's outside load <= valid_cores and its sample coverage >= COVER_MIN."""
    return (w is not None and w["outside_cores"] is not None and w["outside_cores"] <= valid_cores
            and w["coverage"] >= COVER_MIN)


def covering_load(rows1, hz: int, t0: float, t1: float) -> dict | None:
    """The 1 s sampler's covering seconds of the window [t0, t1] (its last sample at or before t0 to its first at or
    after t1): window_load's fields + covered (both brackets exist and no second between them is missing)."""
    w = window_load(rows1, hz, t0, t1, period=1.0)
    if w is not None:
        a = max((r[0] for r in rows1 if r[0] <= t0), default=None)
        b = min((r[0] for r in rows1 if r[0] >= t1), default=None)
        ts = [r[0] for r in rows1 if a is not None and b is not None and a <= r[0] <= b]
        w["covered"] = bool(a is not None and b is not None and all(y - x <= 1.5 for x, y in zip(ts, ts[1:])))
    return w


def idle_load(rows1, hz: int, start: float) -> dict | None:
    """The pre-window sample: the outside load over the 1 s sampler's samples from `start` on (the job idle); None until
    they span GATE_IDLE_S."""
    inside = [r for r in rows1 if r[0] >= start]
    if len(inside) < 2 or inside[-1][0] - inside[0][0] < GATE_IDLE_S - 0.05:
        return None
    return window_load(rows1, hz, inside[0][0], inside[-1][0], period=1.0)


def pre_window(path: Path, start: float) -> dict | None:
    """Rank 0's gate: idle_load over the 1 s sampler's log tail."""
    hz, rows = read_hostload(path, tail_bytes=1 << 13)
    return idle_load(rows, hz, start)


def governing_valid(pre: dict | None, cover: dict | None, valid_cores: float) -> bool:
    """The governing line (lead's 12-20 13:08Z ruling, set before this job's data): the pre-window sample (job idle)
    and the 1 s sampler's covering seconds of the window (none missing) both show outside <= valid_cores."""
    def ok(w):
        return w is not None and w.get("outside_cores") is not None and w["outside_cores"] <= valid_cores

    return ok(pre) and ok(cover) and bool(cover.get("covered"))


def parse_not_before(v: str | None, now: float | None = None) -> float:
    """--not-before: '' (none: 0.0), epoch seconds, or HH:MM[:SS] UTC on today's date -> epoch seconds."""
    if not v:
        return 0.0
    try:
        return float(v)
    except ValueError:
        pass
    h, m, *sec = (int(x) for x in v.split(":"))
    now = time.time() if now is None else now
    return now - now % 86400 + h * 3600 + m * 60 + (sec[0] if sec else 0)


def recent_outside(path: Path, secs: float = 2.0) -> float | None:
    """Rank 0's gate: the outside load over the sampler's last `secs`."""
    hz, rows = read_hostload(path, tail_bytes=1 << 14)
    if len(rows) < 2:
        return None
    w = window_load(rows, hz, rows[-1][0] - secs, rows[-1][0])
    return None if w is None else w["outside_cores"]


class Sampler(threading.Thread):
    """Every SAMPLE_S -> `path` (one flushed line per sample): the wall time, the host's /proc/stat busy (user + nice +
    system + steal, USER_HZ ticks), this job's cgroup CPU usage (cgroup v2 cpu.stat usage_usec; v1 cpuacct.usage), the
    cap CPUs' busy ticks and the host's context switches."""

    def __init__(self, path: Path, period: float = SAMPLE_S, align: bool = False):
        super().__init__(daemon=True)
        self.path, self.period, self.align = path, period, align  # align: on whole multiples of the period
        self.stop_ev, self.hz = threading.Event(), os.sysconf("SC_CLK_TCK")

    @staticmethod
    def job_usage_usec() -> int:
        try:
            for ln in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines():
                if ln.startswith("usage_usec"):
                    return int(ln.split()[1])
        except OSError:
            pass
        for p in ("/sys/fs/cgroup/cpuacct/cpuacct.usage", "/sys/fs/cgroup/cpu,cpuacct/cpuacct.usage"):
            try:
                return int(Path(p).read_text()) // 1000
            except (OSError, ValueError):
                continue
        return -1

    @staticmethod
    def stat() -> tuple[int, int, int]:
        """/proc/stat -> (host busy, cap CPUs' busy, context switches)."""
        host = cap = ctxt = 0
        with open("/proc/stat") as fh:
            for ln in fh:
                if ln.startswith("cpu"):
                    p = ln.split()
                    user, nice, system, _idle, _iow, _irq, _sirq, steal = (int(x) for x in p[1:9])
                    busy = user + nice + system + steal
                    if p[0] == "cpu":
                        host = busy
                    elif int(p[0][3:]) in CAP_CPUS:
                        cap += busy
                elif ln.startswith("ctxt"):
                    ctxt = int(ln.split()[1])
        return host, cap, ctxt

    def run(self):
        with open(self.path, "w") as fh:
            fh.write(f"# t_wall host_busy_ticks job_usage_usec cap_busy_ticks ctxt hz={self.hz} ncpu={os.cpu_count()} "
                     f"cap={sorted(CAP_CPUS)} job_cpus={len(os.sched_getaffinity(0))} period={self.period:g}\n")
            while not self.stop_ev.is_set():
                host, cap, ctxt = self.stat()
                fh.write(f"{time.time():.3f} {host} {self.job_usage_usec()} {cap} {ctxt}\n")
                fh.flush()
                self.stop_ev.wait(self.period - time.time() % self.period if self.align else self.period)


# ------------------------------------------------------------------------------------------------------- launcher


def _cores(n: int) -> list[int]:
    v = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    out = []
    for part in filter(None, v.replace(" ", "").split(",")):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    out = out or list(range(n))
    if len(out) < n:
        raise SystemExit(f"{n} ranks need {n} cores, NEURON_RT_VISIBLE_CORES={v!r}")
    return out[:n]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _tail(p: Path, n: int = 8) -> list[str]:
    try:
        return p.read_text(errors="replace").splitlines()[-n:]
    except OSError:
        return []


def echo_lines(p: Path, at: int) -> tuple[list[str], int]:
    """The ECHO_TAG lines of the log `p` past byte `at` (whole lines only) -> (lines, the new offset)."""
    try:
        with open(p, "rb") as fh:
            fh.seek(at)
            data = fh.read()
    except OSError:
        return [], at
    end = data.rfind(b"\n") + 1
    return [ln for ln in data[:end].decode(errors="replace").splitlines() if ECHO_TAG in ln], at + end


def compile_age() -> float | None:
    """The age (s) of the oldest neuronx-cc process in this job (the lite backend's compile subprocesses), or None."""
    try:
        up = float(Path("/proc/uptime").read_text().split()[0])
    except OSError:
        return None
    hz = os.sysconf("SC_CLK_TCK")
    age = None
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            cmd = (p / "cmdline").read_bytes()
            if b"neuronx-cc" not in cmd and b"neuronx_cc" not in cmd:
                continue
            start = int((p / "stat").read_text().rsplit(")", 1)[1].split()[19]) / hz
        except (OSError, ValueError, IndexError):
            continue
        age = max(age or 0.0, up - start)
    return age


def pin_off_cap() -> list[int]:
    """Keep this process (and the ranks it spawns) off the agents' CPU cap."""
    cpus = sorted(os.sched_getaffinity(0) - CAP_CPUS)
    if cpus:
        os.sched_setaffinity(0, cpus)
    return cpus


def spawn(n: int, argv: list[str], env_extra: dict, out: Path, comm_port: int, stall_s: float,
          timeout_s: float) -> dict:
    """Run n rank processes of this module (argv + --rank r --world n --port P), one core each, in fresh temp working
    directories -> {"rc", "stopped", "seconds"}. Kills every rank on a stall (no rank log grew for stall_s while no
    neuronx-cc ran, or one compile ran past COMPILE_MAX_S), past timeout_s, or 120 s after a rank exited non-zero (the
    others would wait in a collective)."""
    port = _free_port()
    procs, logs = [], []
    cores = _cores(n)
    for r, core in enumerate(cores):
        env = dict(os.environ)
        env.update(env_extra)
        env.update(NEURON_RT_NUM_CORES="1", NEURON_RT_VISIBLE_CORES=str(core), RANK=str(r), WORLD_SIZE=str(n),
                   LOCAL_RANK=str(r), LOCAL_WORLD_SIZE=str(n), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
                   NEURON_RT_ROOT_COMM_ID=f"127.0.0.1:{comm_port}", PYTHONUNBUFFERED="1",
                   PYTHONPATH=os.pathsep.join(filter(None, (ROOT, os.environ.get("PYTHONPATH")))))
        if os.environ.get("GLM_EXEC_BARRIER", "0") != "1":  # (the service's rank environment: frontend.py)
            env["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
        env["NEURON_RT_EXEC_TIMEOUT"] = str(max(3600, int(env.get("NEURON_RT_EXEC_TIMEOUT", "0") or 0)))
        env.setdefault("NEURON_LIBTORCH_COMPILATION_TIMEOUT", "7200")
        env.setdefault("NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS", "256")
        env.setdefault("OMP_NUM_THREADS", "4")
        wd = tempfile.mkdtemp(prefix=f"dpool_r{r}_")
        lp = out / f"dpool_r{r:02d}.log"
        with open(lp, "wb") as fh:
            procs.append(subprocess.Popen([sys.executable, "-m", MOD, *argv, "--rank", str(r), "--world", str(n),
                                           "--port", str(port)], env=env, cwd=wd, stdin=subprocess.DEVNULL,
                                          stdout=fh, stderr=subprocess.STDOUT))
        logs.append(lp)
    print(f"[{time.time() - T0:8.1f}s] {n} ranks on cores {cores[0]}-{cores[-1]} (gloo {port}, root comm {comm_port})",
          flush=True)
    t0 = last = time.time()
    sizes, stopped, failed_at, echo_at = None, None, None, 0
    while any(p.poll() is None for p in procs):
        time.sleep(5)
        s = [lp.stat().st_size if lp.exists() else 0 for lp in logs]
        if s != sizes:
            sizes, last = s, time.time()
        lines, echo_at = echo_lines(logs[0], echo_at)  # rank 0's phase lines -> the job's output
        for ln in lines:
            print(f"[{time.time() - T0:8.1f}s] r0 {ln}", flush=True)
        age = compile_age() if time.time() - last > stall_s / 2 else None
        if age is not None and age < COMPILE_MAX_S:
            last = time.time()  # a compile in flight: progress
        bad = [r for r, p in enumerate(procs) if p.poll() not in (None, 0)]
        if bad and failed_at is None:
            failed_at = time.time()
        if failed_at is not None and time.time() - failed_at > 120:
            stopped = f"rank(s) {bad} exited non-zero"
        elif time.time() - last > stall_s:
            stopped = (f"stall: no rank printed for {stall_s:.0f} s" + (f" (a compile has run {age:.0f} s)" if age
                                                                         else " and no compile ran"))
        elif time.time() - t0 > timeout_s:
            stopped = f"timeout: {timeout_s:.0f} s"
        if stopped:
            for p in procs:
                if p.poll() is None:
                    p.kill()
            break
    rc = [p.wait() for p in procs]
    for ln in echo_lines(logs[0], echo_at)[0]:
        print(f"[{time.time() - T0:8.1f}s] r0 {ln}", flush=True)
    secs = round(time.time() - t0, 1)
    print(f"[{time.time() - T0:8.1f}s] done in {secs} s, rc {rc}{', STOPPED: ' + stopped if stopped else ''}",
          flush=True)
    if stopped or any(rc):
        for r in sorted(set([0] + [r for r, c in enumerate(rc) if c])):
            print(f"  rank {r} last lines:", *[f"\n    {ln}" for ln in _tail(logs[r])], flush=True)
    return {"rc": rc, "stopped": stopped, "seconds": secs}


# --------------------------------------------------------------------------------------------------- rank side


def _init(a):
    """Rank side: the gloo world (CPU collectives) and a logger."""
    import datetime

    import torch
    import torch.distributed as dist

    torch.set_num_threads(int(os.environ.get("GLM_RANK_THREADS", "4")))
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{a.port}", rank=a.rank, world_size=a.world,
                            timeout=datetime.timedelta(hours=6))

    def log(*x):
        print(f"[{time.time() - a.t0:8.1f}s r{a.rank}]", *x, flush=True)

    log(f"core {os.environ.get('NEURON_RT_VISIBLE_CORES')} cwd {os.getcwd()} cpus {len(os.sched_getaffinity(0))}")
    return log


class Records:
    """One JSON line per record in DIR/rank_NN.jsonl (flushed: a killed run keeps what it measured)."""

    def __init__(self, out: Path, rank: int):
        self.path, self.rank = out / f"rank_{rank:02d}.jsonl", rank
        self.path.write_text("")

    def __call__(self, kind: str, **kw):
        with open(self.path, "a") as fh:
            fh.write(json.dumps(dict(kind=kind, rank=self.rank, t=round(time.time(), 3), **kw)) + "\n")


def iter_plan(ecfg, B: int, C: int, form: str, salt: int = 0, start: int | None = None):
    """A fresh full-width spec iteration plan (`worker.spec_full_plan`'s fields) at bucket C: every block of every DP
    group live, synthetic acceptance ACCEPT (at most k), rows from `start` (default C - START_BACK); form "warm": every
    block on scratch slot 0 at arena base 0 (the warm-up's); "slots": block i in request slot i + 1, its KDA ring
    (`EngineConfig.kslot`) and arena base i x REQ_STRIPES stripes."""
    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.service.scheduler import Plan

    n, dp = ecfg.spec_n, ecfg.dp
    P = B // n
    start = C - START_BACK if start is None else start
    tok = lambda g, i, r: 1000 + (7919 * ((g * B + n * i + r) + 104729 * salt)) % 150000  # noqa: E731
    if form == "warm":
        slots, kall, base = (0,) * P, ((0,) * ecfg.kda_ring,) * P, (0,) * P
    else:
        assert P <= ecfg.slots - 1 and P <= ecfg.spec_slots, (P, ecfg.slots, ecfg.spec_slots)
        stripe = dsa.stripe(int(getattr(ecfg, "arena_cp", 1) or 1))
        slots = tuple(range(1, P + 1))
        kall = tuple(tuple(ecfg.kslot(s, j) for j in range(ecfg.kda_ring)) for s in slots)
        base = tuple(i * REQ_STRIPES * stripe for i in range(P))
        assert base[-1] + C <= ecfg.arena_tokens * int(getattr(ecfg, "arena_cp", 1) or 1), (base, C)
    sp = {"live": [(1,) * P] * dp, "slots": [slots] * dp, "kall": [kall] * dp,
          "a_in": [(min(ACCEPT, ecfg.mtp_k),) * P] * dp, "use": [(1,) * P] * dp, "tail": [(0,) * P] * dp,
          "planned": [0, 0], "base": [base] * dp,
          "fresh": [tuple((start,) + tuple(tok(g, i, r) for r in range(n)) + (0,) for i in range(P))
                    for g in range(dp)]}
    return Plan("spec", [[None] * P for _ in range(dp)], None, ("spec", B, C), spec=sp)


def selftest_order(cases, bmax: int) -> list:
    """The plan's first device checks lead (the KDA quad chain and the chunked CP select at the widest bucket), the
    rest of the replica's list after them in its order."""
    first = [f"kda_chain4_b{bmax}", f"dsa_cp_decode_select_b{bmax}"]
    lead = [c for name in first for c in cases if c.name == name]
    return lead + [c for c in cases if c.name not in first]


def free_hbm_bytes(eng) -> tuple[int, list[str]]:
    """Allocate-until-refused (256 / 64 / 16 MiB device tensors after `runtime.release_cached`), freed again -> (bytes,
    the refusals) (as `worker.free_hbm_probe`)."""
    import torch

    from merlin.serving.glm5_flash.neuron import runtime as rt

    rt.release_cached()
    held, n, why = [], 0, []
    for size in (256 << 20, 64 << 20, 16 << 20):
        while n < (30 << 30):
            try:
                t = torch.zeros(size, dtype=torch.uint8, device=eng.dev)
                t.reshape(-1)[:1].cpu()
            except Exception as ex:  # noqa: BLE001 - the refusal ends this step size
                why.append(f"{size >> 20} MiB refused after {n / 2**30:.3f} GiB: {str(ex)[:160]}")
                break
            held.append(t)
            n += size
    del held
    rt.release_cached()
    return n, why


def arena_page_bytes(eng) -> int:
    """This rank's arena bytes per physical page over every DSA layer, the MTP layer's included (lat + pooled keys)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    nb = lambda t: t.numel() * t.element_size()  # noqa: E731
    tot = sum(nb(t) for d in (getattr(eng, "lat", {}), getattr(eng, "pk", {})) for t in d.values())
    mp = getattr(eng, "mpools", ()) or ()
    if len(mp) == 4:
        tot += nb(mp[0]) + nb(mp[3])
    pages = int(getattr(eng.ecfg, "arena_tokens", 0) or 0) // dsa.ARENA_PAGE
    return tot // pages if pages else 0


def compile_error(exc) -> bool:
    """Is a pass-0 failure the compiler's (neuronx-cc refused a region: the same graph, so the same failure, on every
    rank, before any of its collectives ran)?"""
    msg = f"{type(exc).__name__}: {exc}"
    return "BackendCompilerFailed" in msg or "neuronx-cc" in msg or "[NCC_" in msg


def _bcast(a, dist, value):
    """Rank 0's value on every rank (gloo)."""
    box = [value if a.rank == 0 else None]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def worker(a) -> None:
    import torch
    import torch.distributed as dist

    log = _init(a)
    out = Path(a.out)
    rec = Records(out, a.rank)
    from merlin.serving.glm5_flash.service import selftest as ST
    from merlin.serving.glm5_flash.service import settings as S
    from merlin.serving.glm5_flash.service import worker as W

    def say(*x):  # a phase line (rank 0's: echoed to the job's output)
        log(ECHO_TAG, *x)

    stub = S.stub_enabled()
    ecfg = S.engine_config()
    assert ecfg.pd_decode and ecfg.dp_spec and ecfg.mtp_k == 3 and ecfg.world == a.world, ecfg
    shapes = shape_order(S.warm_shapes(ecfg))
    log(f"profile {S.profile().name}: {len(shapes)} verify shapes, rows {ecfg.spec_rows}, buckets {ecfg.spec_buckets}, "
        f"slots {ecfg.slots} (KDA {ecfg.kda_slots}), arena {ecfg.arena_tokens} tokens x cp {ecfg.arena_cp}")
    rec("config", profile=S.profile().name, shapes=[list(s) for s in shapes], spec_rows=list(ecfg.spec_rows),
        buckets=list(ecfg.spec_buckets), slots=ecfg.slots, kda_slots=ecfg.kda_slots, arena_tokens=ecfg.arena_tokens,
        stub=stub)
    t0 = time.time()
    eng = W.build_engine(ecfg, a.rank, a.world, log)
    rec("engine", seconds=round(time.time() - t0, 1), weight_bytes=getattr(eng, "weight_bytes", None))
    say(f"engine in {time.time() - t0:.0f} s")
    # 1. the startup self-test: the decode-only replica's verify-path cases, the plan's first two checks leading
    t0 = time.time()
    bmax = max(ecfg.spec_rows)
    try:
        cases = ST.stub_cases() if stub else selftest_order(ST.device_cases(eng, a.rank, a.world, log), bmax)
    except BaseException as exc:  # noqa: BLE001 - as selftest.run_engine
        log(f"SELFTEST FAIL setup error {type(exc).__name__}: {str(exc)[:500]}")
        sys.stdout.flush()
        os._exit(ST.SETUP_CODE)
    names = [c.name for c in cases]
    if not stub:
        missing = [nm for nm in (f"kda_chain4_b{bmax}", f"dsa_cp_decode_select_b{bmax}") if nm not in names]
        if missing:
            log(f"SELFTEST FAIL setup: the plan's first checks are not registered: {missing}")
            rec("selftest_missing", missing=missing)
            sys.stdout.flush()
            os._exit(ST.SETUP_CODE)
    say(f"self-test: {len(cases)} cases: {names}")
    res = ST.run(cases, say, release=None if stub else W._release_quiet)  # (exits non-zero on any failure)
    rec("selftest", seconds=round(time.time() - t0, 1), cases=res)
    say(f"SELFTEST all {len(res)} cases passed in {time.time() - t0:.0f} s")
    W._release(log, "self-test")
    # 2. the request pools
    if hasattr(eng, "alloc_pools"):
        eng.alloc_pools()
    W._release(log, "pools")
    rec("pools", pool_bytes=getattr(eng, "pool_bytes", None), page_bytes=arena_page_bytes(eng) if not stub else 0)
    # 3. pass 0 of the verify shapes (compile / load), in order, while before the warm deadline
    loaded = []
    for i, (kind, B, C) in enumerate(shapes):
        if _bcast(a, dist, time.time() - a.t0 > a.warm_end_s):
            say(f"warm deadline ({a.warm_end_s:.0f} s): {len(shapes) - i} shapes not loaded")
            rec("warm_skipped", shapes=[list(s) for s in shapes[i:]])
            break
        if not stub:
            W._release_quiet()
        t1 = time.perf_counter()
        failed = 0
        try:
            h = eng.spec_launch(iter_plan(ecfg, B, C, "warm", salt=0))
            if tuple(h.shape) != ("spec", B, C):
                raise RuntimeError(f"launched {h.shape}, expected spec {B}x{C}")
            eng.spec_read(h)
        except Exception as exc:  # noqa: BLE001 - a shape that does not load (HBM) is the plan's kill line
            err = f"{type(exc).__name__}: {str(exc)[:400]}"
            cc = compile_error(exc)
            say(f"{'COMPILE' if cc else 'LOAD'} FAIL spec {B}x{C} pass 0: {err}")
            rec("load_fail", B=B, C=C, compile=cc, error=err)
            sys.stdout.flush()
            if not cc:
                os._exit(7)
            failed = 1  # a compile failure is the same on every rank (one graph): skip the shape on all of them
        flag = torch.tensor([failed], dtype=torch.int32)  # every rank's outcome of this shape (gloo)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        failed = int(flag.item())
        if failed:
            continue
        dt = (time.perf_counter() - t1) * 1e3
        rec("pass0", B=B, C=C, ms=round(dt, 1))
        say(f"warm {i + 1}/{len(shapes)}: spec {B}x{C} pass 0: {dt:.1f} ms")
        loaded.append((kind, B, C))
    # 4. the pipelined bucket transitions (the served loop's row-bucket changes: prep regions per (B0, B1)), before the
    # timed phase: every compile and load comes first (the quiet protocol)
    Ctop = max(C for _, _, C in loaded) if loaded else None
    for B0 in sorted(ecfg.spec_rows):
        for B1 in sorted(b for b in ecfg.spec_rows if b < B0):
            if Ctop is None or ("spec", B0, Ctop) not in loaded or ("spec", B1, Ctop) not in loaded:
                continue
            if _bcast(a, dist, time.time() - a.t0 > a.warm_end_s + 300):
                break
            if not stub:
                W._release_quiet()
            t1 = time.perf_counter()
            h = eng.spec_launch(iter_plan(ecfg, B0, Ctop, "warm", salt=0))
            h2 = eng.spec_launch(iter_plan(ecfg, B1, Ctop, "warm", salt=0), h)
            eng.spec_read(h)
            eng.spec_read(h2)
            dt = (time.perf_counter() - t1) * 1e3
            rec("pair", B0=B0, B1=B1, C=Ctop, ms=round(dt, 1))
            say(f"warm pipelined spec {B0} -> {B1} rows at {Ctop}: {dt:.1f} ms")
    if not stub:
        W._release_quiet()
    # 5. the timed cases (same order), each after the quiet gate, while before the timing deadline
    hl, hl1 = out / "hostload.tsv", out / "hostload_1s.tsv"
    xch = W.Exchange(a.rank)
    forms = ("warm",) if stub else FORMS
    t_timed, n_timed, n_valid = time.time(), 0, 0
    nb = time.strftime("%H:%M:%SZ", time.gmtime(a.not_before)) if a.not_before else "none"
    say(f"timed phase: {len(loaded) * len(forms)} cases; not before {nb}; each waits until the pre-window sample (1 s "
        f"sampler, job idle >= {GATE_IDLE_S:g} s) shows outside <= {a.valid_cores:g} cores (polls every "
        f"{a.gate_poll_s:g} s; no wait past {a.gate_end_s:.0f} s, now {time.time() - a.t0:.0f} s; no case past "
        f"{a.time_end_s:.0f} s)")
    idle_from = time.time()
    for kind, B, C in loaded:
        for form in forms:
            if _bcast(a, dist, time.time() - a.t0 > a.time_end_s):
                say(f"timing deadline ({a.time_end_s:.0f} s): spec {B}x{C} {form} and the rest not timed")
                rec("time_skipped", B=B, C=C, form=form)
                break
            for attempt in (0, 1):
                gw, pre, quiet = gate(a, hl1, dist, say, idle_from)
                r = timed_case(eng, ecfg, B, C, form, xch, attempt)
                idle_from = time.time()
                w = cov = None
                if a.rank == 0:
                    hz, rows = read_hostload(hl, tail_bytes=1 << 16)
                    w = window_load(rows, hz, r["t0"], r["t1"])  # the 0.2 s in-window reading (kept, not governing)
                    cov = covering_now(hl1, r["t0"], r["t1"])
                ok = _bcast(a, dist, governing_valid(pre, cov, a.valid_cores))
                again = attempt == 0 and not ok
                n_timed, n_valid = n_timed + 1, n_valid + ok
                rec("case", B=B, C=C, form=form, attempt=attempt, gate_wait_s=gw, pre=pre, quiet=quiet, cover=cov,
                    load=w, retime=again, **r)
                med = statistics.median(r["iters_ms"])
                say(f"spec {B}x{C} {form} (attempt {attempt}): pass 1 {r['pass1_ms']:.1f} ms, pipelined median "
                    f"{med:.2f} ms (min {min(r['iters_ms']):.2f}, max {max(r['iters_ms']):.2f}), accepts "
                    f"{r['accepts']}, gate {gw:.1f} s; outside: pre-window {_oc(pre)} (job idle), covering seconds "
                    f"{_oc(cov)} ({(cov or {}).get('span_s')} s, covered {(cov or {}).get('covered')}), 0.2 s "
                    f"in-window {_oc(w)} (not governing): {'VALID' if ok else 'INVALID'}"
                    + (" -> re-time" if again else ""))
                if not again:
                    break
        else:
            continue
        break
    say(f"timed phase done: {n_timed} windows ({n_valid} VALID) in {time.time() - t_timed:.0f} s")
    # 6. free HBM with every shape loaded and the arena allocated
    if not stub:
        nbytes, why = free_hbm_bytes(eng)
        rec("free_hbm", bytes=nbytes, gib=round(nbytes / 2**30, 3), refusals=why)
        say(f"free HBM: {nbytes / 2**30:.3f} GiB ({'; '.join(why)})")
    dist.all_reduce(torch.zeros(1))  # CPU barrier (gloo's dist.barrier() asks the neuron device: t512_union j11)
    rec("done")
    say("done")


def gate(a, hl1: Path, dist, say, idle_from: float) -> tuple[float, dict | None, bool]:
    """The quiet protocol (lead 12-20) with the 13:08Z ruling: rank 0 waits until the wall clock is past a.not_before
    and the pre-window sample -- the outside load over the 1 s sampler's seconds since max(idle_from + GATE_SETTLE_S,
    now - a.gate_poll_s), the job idle, at least GATE_IDLE_S of them -- is <= a.valid_cores (unknown counts as above),
    polling every a.gate_poll_s and saying so every GATE_LOG_S; no wait past a.gate_end_s from the start. Every rank
    leaves together -> (waited s, the pre-window sample at the exit, quiet)."""
    res = None
    if a.rank == 0:
        t0 = told = time.time()
        pre, quiet = None, False
        while time.time() - a.t0 < a.gate_end_s:
            now = time.time()
            left = a.gate_end_s - (now - a.t0)
            if now < a.not_before:
                if now - told >= GATE_LOG_S:
                    say(f"quiet gate: waited {now - t0:.0f} s for the not-before time "
                        f"{time.strftime('%H:%M:%SZ', time.gmtime(a.not_before))}")
                    told = now
                time.sleep(max(0.0, min(a.gate_poll_s, a.not_before - now, left)))
                continue
            pre = pre_window(hl1, max(idle_from + GATE_SETTLE_S, now - a.gate_poll_s))
            if pre is None:  # fewer than GATE_IDLE_S idle seconds sampled yet
                time.sleep(max(0.0, min(0.5, left)))
                continue
            quiet = pre["outside_cores"] is not None and pre["outside_cores"] <= a.valid_cores
            if quiet:
                break
            if now - told >= GATE_LOG_S:
                say(f"quiet gate: waited {now - t0:.0f} s, pre-window outside {pre['outside_cores']} cores > "
                    f"{a.valid_cores:g} (no wait past {a.gate_end_s:.0f} s, now {now - a.t0:.0f} s)")
                told = now
            time.sleep(max(0.0, min(a.gate_poll_s, left)))
        res = (round(time.time() - t0, 1), pre, quiet)
        if res[0] >= GATE_LOG_S:
            say(f"quiet gate: {'open' if quiet else 'NOT quiet, past --gate-end-s'} after {res[0]:.0f} s, pre-window "
                f"outside {_oc(pre)} cores")
    return _bcast(a, dist, res)


def _oc(w: dict | None):
    return None if w is None else w.get("outside_cores")


def covering_now(hl1: Path, t0: float, t1: float, wait_s: float = 3.0) -> dict | None:
    """Rank 0, after a window: covering_load once the 1 s sampler has its first sample at or after t1 (<= wait_s)."""
    end = time.time() + wait_s
    while True:
        hz, rows = read_hostload(hl1, tail_bytes=1 << 13)
        if any(r[0] >= t1 for r in rows) or time.time() >= end:
            return covering_load(rows, hz, t0, t1)
        time.sleep(0.2)


def timed_case(eng, ecfg, B: int, C: int, form: str, xch, attempt: int) -> dict:
    """Pass 1 (one fresh iteration, launch to read), then one fresh iteration and ITERS pipelined ones (launch the next
    from the in-flight one, the gloo exchange, read the in-flight one: worker.serve_spec's order) -> the read-to-read
    intervals (ms), the pipelined window (wall), and the blocks' acceptances (every block's a == ACCEPT: the synthetic
    target reached the device)."""
    salt = 1 + 2 * attempt + (form == "slots")
    t1 = time.perf_counter()
    eng.spec_read(eng.spec_launch(iter_plan(ecfg, B, C, form, salt=salt)))
    pass1 = (time.perf_counter() - t1) * 1e3
    plan = iter_plan(ecfg, B, C, form, salt=salt + 7)
    gc.collect()
    gc.freeze()
    gc.disable()
    try:
        tw0 = time.time()
        t1 = time.perf_counter()
        h = eng.spec_launch(plan)
        reads, infos = [], []
        for _ in range(ITERS):
            h2 = eng.spec_launch(plan, h)
            xch(None)
            infos.append(eng.spec_read(h))
            reads.append(time.perf_counter())
            h = h2
        infos.append(eng.spec_read(h))
        reads.append(time.perf_counter())
        tw1 = time.time()
    finally:
        gc.enable()
        gc.unfreeze()
    iters = [round((reads[i] - reads[i - 1]) * 1e3, 3) for i in range(1, len(reads))]
    acc = [blk[0] for info in infos for grp in info for blk in grp]  # every block's a, every iteration
    return dict(pass1_ms=round(pass1, 2), iters_ms=iters, first_read_ms=round((reads[0] - t1) * 1e3, 2),
                mean_ms=round((reads[-1] - t1) * 1e3 / (ITERS + 1), 3),
                accept_ok=bool(acc) and all(v == ACCEPT for v in acc), accepts=sorted(set(acc)), t0=round(tw0, 3),
                t1=round(tw1, 3))


# --------------------------------------------------------------------------------------------------------- report


def line_verdict(ms: float, B: int, C: int) -> str:
    go, kill = GO.get((B, C)), KILL.get((B, C))
    return (("" if go is None else f"; go <= {go:g}: {'PASS' if ms <= go else 'MISS'}")
            + ("" if kill is None else f"; kill > {kill:g}: {'KILL' if ms > kill else 'no'}"))


def report(out: Path, run: dict) -> dict:
    """The per-rank records + the samplers' logs -> DIR/dpool.json, the table and the verdict lines (every go / kill
    line on the warm form's median over its least-loaded attempt; VALID per the governing line: `governing_valid`)."""
    recs = []
    for p in sorted(out.glob("rank_*.jsonl")):
        for ln in p.read_text().splitlines():
            try:
                recs.append(json.loads(ln))
            except ValueError:
                continue
    hz, rows = read_hostload(out / "hostload.tsv")
    hz1, rows1 = read_hostload(out / "hostload_1s.tsv")
    r0 = [r for r in recs if r["rank"] == 0]
    cfg = next((r for r in r0 if r["kind"] == "config"), {})
    shapes = [tuple(s[1:]) for s in cfg.get("shapes", [])]
    cases = {}
    for r in recs:
        if r["kind"] == "case":
            cases.setdefault((r["B"], r["C"], r["form"]), []).append(r)
    vc = run["valid_cores"]
    table, lines = [], []
    for B, C in sorted(shapes):
        row = dict(B=B, C=C)
        p0 = [r["ms"] for r in recs if r["kind"] == "pass0" and (r["B"], r["C"]) == (B, C)]
        row["pass0_ms_max"] = max(p0) if p0 else None
        for form in FORMS:
            rs = cases.get((B, C, form), [])
            mine = [r for r in rs if r["rank"] == 0]
            if not mine:
                continue
            for r in mine:  # the whole logs' windows (rank 0 read tails)
                r["load_full"] = window_load(rows, hz, r["t0"], r["t1"])  # 0.2 s in-window: kept, not governing
                r["cover_full"] = covering_load(rows1, hz1, r["t0"], r["t1"])
                r["valid"] = governing_valid(r.get("pre"), r["cover_full"], vc)
            best = min(mine, key=lambda r: (not r["valid"], _oc(r["cover_full"]) or 0.0))
            meds = [statistics.median(r["iters_ms"]) for r in rs if r["attempt"] == best["attempt"]]
            ld = best["load_full"] or {}
            row[form] = dict(pass1_ms=best["pass1_ms"], median_ms=round(statistics.median(best["iters_ms"]), 2),
                             mean_ms=round(statistics.mean(best["iters_ms"]), 2), min_ms=min(best["iters_ms"]),
                             max_ms=max(best["iters_ms"]), iters_ms=best["iters_ms"], attempt=best["attempt"],
                             attempts=len(mine), load=ld, pre=best.get("pre"), cover=best["cover_full"],
                             gate_wait_s=best["gate_wait_s"], valid=best["valid"],
                             accept_ok=all(r["accept_ok"] for r in rs),
                             rank_median_spread_ms=round(max(meds) - min(meds), 3) if meds else None,
                             all_attempts=[dict(attempt=r["attempt"], median_ms=round(statistics.median(r["iters_ms"]), 2),
                                                pre=r.get("pre"), cover=r["cover_full"], load=r["load_full"],
                                                valid=r["valid"]) for r in mine])
        table.append(row)
        w, s = row.get("warm"), row.get("slots")
        if w:
            lines.append(f"RESULT spec {B} rows x {C}: pass 1 {w['pass1_ms']:.1f} ms, pipelined median "
                         f"{w['median_ms']:.2f} (mean {w['mean_ms']:.2f}, min {w['min_ms']:.2f}, max {w['max_ms']:.2f})"
                         f"; slots form median {s['median_ms'] if s else '-'}; outside: pre-window {_oc(w['pre'])} "
                         f"(job idle), covering seconds {_oc(w['cover'])} ({(w['cover'] or {}).get('span_s')} s): "
                         f"{'VALID' if w['valid'] else 'INVALID'}; 0.2 s in-window {w['load'].get('outside_cores')} "
                         f"(not governing), cap {w['load'].get('cap_cores')}; accepts ok {w['accept_ok']}; pass 0 "
                         f"{row['pass0_ms_max']} ms" + line_verdict(w["median_ms"], B, C))
    free = [r for r in recs if r["kind"] == "free_hbm"]
    pools = [r for r in recs if r["kind"] == "pools"]
    hbm = None
    if free:
        lo = min(free, key=lambda r: r["bytes"])
        page = max((r.get("page_bytes") or 0) for r in pools) if pools else 0
        hbm = dict(min_gib=lo["gib"], min_rank=lo["rank"], max_gib=max(r["gib"] for r in free),
                   per_rank_gib=[r["gib"] for r in sorted(free, key=lambda r: r["rank"])],
                   page_bytes_measured=page, spare_pages_plan=int(lo["bytes"] // PLAN_PAGE_BYTES),
                   spare_pages_measured=int(lo["bytes"] // page) if page else None,
                   shapes_loaded=len({(r["B"], r["C"]) for r in recs if r["kind"] == "pass0"}))
        lines.append(f"RESULT free HBM ({hbm['shapes_loaded']} verify shapes loaded, 90-page arena): min "
                     f"{hbm['min_gib']:.3f} GiB (rank {hbm['min_rank']}), max {hbm['max_gib']:.3f}; spare pages "
                     f"{hbm['spare_pages_plan']} (/ 26.7 MB), {hbm['spare_pages_measured']} (/ measured "
                     f"{page / 1e6:.2f} MB); go >= {FREE_HBM_GO_GIB}: "
                     f"{'PASS' if hbm['min_gib'] >= FREE_HBM_GO_GIB else 'MISS'}")
    fails = [r for r in recs if r["kind"] == "load_fail"]
    if fails:
        ccf = sorted({(r["B"], r["C"]) for r in fails if r.get("compile")})
        lines.append(f"RESULT load failures: {[(r['rank'], r['B'], r['C'], r['error'][:80]) for r in fails[:4]]}"
                     + (f"; compile failures (shape skipped, the rest timed): {ccf}" if ccf else "")
                     + " -> KILL (the 24 shapes do not load at 90 pages)")
    st = next((r for r in r0 if r["kind"] == "selftest"), None)
    by = {(t["B"], t["C"]): t for t in table}
    timed = [bc for bc in GO if "warm" in by.get(bc, {})]
    valid = [bc for bc in timed if by[bc]["warm"]["valid"]]
    passed = all(by[bc]["warm"]["median_ms"] <= GO[bc] for bc in timed)
    killed = any("warm" in by.get(bc, {}) and by[bc]["warm"]["median_ms"] > v for bc, v in KILL.items()) or bool(fails)
    done = (len(timed) == len(GO) and hbm is not None and hbm["shapes_loaded"] == len(shapes) and not run.get("stopped")
            and not any(run.get("rc", [1])))
    verdict = ("KILL" if killed else "GO" if done and passed and hbm["min_gib"] >= FREE_HBM_GO_GIB else
               "MISS" if done else "INCOMPLETE")
    lines.append(f"VERDICT device lines: {verdict} ({len(timed)} of {len(GO)} go shapes timed, {len(valid)} VALID "
                 f"(pre-window sample with the job idle and the 1 s covering seconds both <= {vc:g} cores outside); "
                 f"self-test "
                 f"{'passed: ' + str(len(st['cases'])) + ' cases' if st else 'not reached'}; the CPU replay's TPOT "
                 f"line is separate)")
    rep = dict(run=run, verdict=verdict, go_ms=[[B, C, v] for (B, C), v in GO.items()],
               kill_ms=[[B, C, v] for (B, C), v in KILL.items()], free_hbm_go_gib=FREE_HBM_GO_GIB,
               iters=ITERS, accept=ACCEPT, start_back=START_BACK, cover_min=COVER_MIN, table=table, hbm=hbm,
               load_fail=fails, selftest=st, engine=next((r for r in r0 if r["kind"] == "engine"), None),
               pools=next((r for r in r0 if r["kind"] == "pools"), None),
               pairs=[r for r in r0 if r["kind"] == "pair"],
               skipped=[r for r in r0 if r["kind"] in ("warm_skipped", "time_skipped")], config=cfg, lines=lines)
    (out / "dpool.json").write_text(json.dumps(rep, indent=1))
    for ln in lines:
        print(ln, flush=True)
    return rep


# ----------------------------------------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR") or ".")
    ap.add_argument("--world", type=int, default=None, help="ranks (default: the profile's world)")
    ap.add_argument("--stall-s", type=float, default=STALL_S)
    ap.add_argument("--timeout-s", type=float, default=3.7 * 3600, help="the launcher kills the ranks past this")
    ap.add_argument("--warm-end-s", type=float, default=2.75 * 3600, help="no new shape load past this (rank 0)")
    ap.add_argument("--time-end-s", type=float, default=3.4 * 3600, help="no new timed case past this (rank 0)")
    ap.add_argument("--valid-cores", type=float, default=1.0, help="the frozen line: outside load per timed window")
    ap.add_argument("--gate-poll-s", type=float, default=GATE_POLL_S,
                    help="the quiet gate polls the outside load over its last poll period this often")
    ap.add_argument("--gate-end-s", type=float, default=None,
                    help=f"no quiet-gate wait past this (default: --time-end-s - {GATE_RESERVE_S:.0f})")
    ap.add_argument("--not-before", default="",
                    help="no timed case before this wall-clock time: HH:MM[:SS] UTC today, or epoch seconds")
    ap.add_argument("--comm-port", type=int, default=None)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--t0", type=float, default=0.0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.gate_end_s is None:
        a.gate_end_s = a.time_end_s - GATE_RESERVE_S
    a.not_before = parse_not_before(a.not_before)
    if a.worker:
        worker(a)
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cpus = pin_off_cap()
    os.environ["GLM_PROFILE"] = PROFILE
    from merlin.serving.glm5_flash.service import settings as S

    prof = S.profile(PROFILE)
    world = a.world or S.topology(prof)[0]
    sampler = Sampler(out / "hostload.tsv")
    sampler.start()
    sampler1 = Sampler(out / "hostload_1s.tsv", period=1.0, align=True)  # the governing line's 1 s sampler
    sampler1.start()
    head = os.popen(f"git -C {ROOT} rev-parse HEAD 2>/dev/null").read().strip()
    print(f"[{time.time() - T0:8.1f}s] dpool: head {head} profile {PROFILE} world {world} cores "
          f"{os.environ.get('NEURON_RT_VISIBLE_CORES')} job cpus {len(cpus)} (off the cap {sorted(CAP_CPUS)}); valid: "
          f"the pre-window sample (job idle >= {GATE_IDLE_S:g} s, 1 s sampler) and the window's 1 s covering seconds "
          f"both show outside <= {a.valid_cores:g} cores; quiet gate: each case waits until the pre-window sample is "
          f"under the line (polls every {a.gate_poll_s:g} s), no wait past {a.gate_end_s:.0f} s; deadlines warm "
          f"{a.warm_end_s:.0f} s, time "
          f"{a.time_end_s:.0f} s, stop {a.timeout_s:.0f} s; no timed case before "
          f"{time.strftime('%Y-%m-%d %H:%M:%SZ', time.gmtime(a.not_before)) if a.not_before else 'any time'}",
          flush=True)
    env = dict(GLM_PROFILE=PROFILE, GLM_MTP=str(prof.mtp_k))
    env["GLM_SELFTEST_TIMEOUT_S"] = os.environ.get("GLM_SELFTEST_TIMEOUT_S", "1800")  # cold compiles of the new widths
    # the root communicator's port: off the service's (settings.COMM_PORTS), per core placement (a job beside this one
    # on other cores cannot share it)
    port = a.comm_port or 62100 + _cores(world)[0]
    common = ["--worker", "--out", str(out), "--t0", repr(T0), "--warm-end-s", str(a.warm_end_s), "--time-end-s",
              str(a.time_end_s), "--valid-cores", str(a.valid_cores), "--gate-poll-s", str(a.gate_poll_s),
              "--gate-end-s", str(a.gate_end_s), "--not-before", repr(a.not_before)]
    run = spawn(world, common, env, out, port, a.stall_s, a.timeout_s)
    run.update(head=head, valid_cores=a.valid_cores, gate_poll_s=a.gate_poll_s, gate_end_s=a.gate_end_s,
               not_before=a.not_before,
               warm_end_s=a.warm_end_s, time_end_s=a.time_end_s, cores=os.environ.get("NEURON_RT_VISIBLE_CORES"),
               job_cpus=len(cpus))
    for smp in (sampler, sampler1):
        smp.stop_ev.set()
        smp.join(timeout=5)
    report(out, run)  # (a KILL / MISS verdict is a measurement: the job fails only when the run did not complete)
    sys.exit(0 if not run["stopped"] and not any(run["rc"]) else 4)


if __name__ == "__main__":
    main()
