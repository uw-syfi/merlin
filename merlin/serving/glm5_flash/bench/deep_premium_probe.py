"""glm-agentx-uc-c32 plan 9 step 2a: where does the in-situ deep premium of the C32 verify step live?

profiler-deep (six warm ladders) found that the served k = 3 verify step (16 rows per DP group, 4 requests x 4 rows)
grows about 20.9 ms of device time from 32k to 1M, of which the 14 isolated CP-8 DSA decode sites (plan 9 step 1, j49)
explain about 7.3 ms; the rest is an in-situ excess at Pl >= 12288 inside the DSA-bearing launches (DKKK, DK, MTP).
This probe, frozen by profiler-deep, runs one 32-rank replica of AGENTX_UC_C32 (TP8 x DP4, the world-32 EP group: the
service's groups, no others) and times four arms at the verify buckets 262144, 393216 and 1048576:

    python -m merlin.serving.glm5_flash.bench.deep_premium_probe --out DIR       (32 cores: NEURON_RT_VISIBLE_CORES)

  A  10 fresh synchronous iterations (`Engine.spec_launch` + `spec_read`) of the warm-up form (`worker.spec_full_plan`
     B 16: every block on scratch slot 0, arena base 0, positions C - 4 .. C - 1; fixed tokens); per visit: the median.
  B  each served region NEFF of the iteration (prep, KKK, DKKK, DK, head, combine, mtp, next; DKKK: the first block,
     layers 3-6) relaunched B_LAUNCHES = 20 times back to back on its own inputs (the arguments of its first call in
     one recorded iteration of that bucket, captured in process by wrapping the engine's compiled-function table: no
     served-code change, no flag); a chain = the 20 launches from the first enqueue to the last one's completion, its
     per-launch time = chain / 20; B_CHAINS chains per region and visit, each after a CPU barrier; per visit: the
     median of the chains (governing) and their minimum.
  C  the isolated CP decode site (`dsa.cp_decode`, B 16 n 4, unfused: fuse 0) with layer 3's weights, the engine's
     layer-3 arena (base 0 + tp_rank, positions C - 4 .. C - 1) and the real TP8 all-gather / reduce-scatter
     (`engine._tp_gather`, `engine._tp_rs`), every rank at once: `runtime.bench` per-call pipelined time (4 in flight,
     50 calls, 5 warm).
  D  the same site and inputs with plan 16 j52's local stand-ins for the collectives (all-gather = cp copies
     concatenated, reduce-scatter = this rank's slice) on rank 0 alone (the other ranks idle at a CPU barrier): the
     control.

Order: rounds of six visits ABBA over the buckets (262k, 1M, 393k, 393k, 1M, 262k), all four arms per visit (A, B,
C, D). Before each round, rank 0 runs the quiet gate: the pre-window outside load -- the host's /proc/stat user + nice
+ system + steal minus this job's cgroup cpu.stat usage, over the launcher's 1 s samples of the last GATE_WIN_S = 10 s,
every rank idle -- must be <= GATE_LINE = 1.0 core; it re-polls every 10 s and waits up to GATE_MAX_WAIT_S = 10 min,
then runs the round anyway (a round that never saw quiet does not count). The in-window load is recorded as
information only. Rounds run until TARGET_ROUNDS = 8 count, MAX_ROUNDS ran or --time-end-s passed.
Statistic: per round and bucket, the mean of the bucket's two visits; G = the median over counting rounds of the
per-round 1M - 262k difference (and 393k - 262k), per arm and per region (rank 0's times).
Frozen predictions (profiler-deep): G_A = 17.1 ms (14-20), 393k - 262k = 6.5 ms (3.5-9.5); G_DKKK = 1.2 ms per launch
(0.9-1.5), G_DK = 1.2, G_mtp = 3.6 (2.7-4.5); the non-DSA regions' sum of G = 0 +- 0.7 ms; G_C = G_D = 0.32 ms
(0.25-0.40). Frozen reading (`verdict`): INVALID below 5 counting rounds or G_A < 12 ms; CONFIRMED when G_DKKK - G_C
>= 0.5 ms, the non-DSA sum <= 2 ms and G_C - G_D <= 0.15 ms; REFUTED (host or runtime) when 10 G_DKKK + G_DK + G_mtp +
the non-DSA sum <= 0.6 G_A; REFUTED (other regions) when the non-DSA sum >= 4 ms; REFUTED (collectives) when G_C - G_D
>= 0.5 ms; anything else partial.

Step 2b (--step 2b; plan 9's c7f396bb, whose AGENTX_UC_C32 runs the CP decode sites at fuse 2): arms A and B only, the
same buckets, order, gate and statistics; the run stops before its warm-up unless dsa's own gates put the B 16 n 4 site
at level 2 with the in-kernel scores at every bucket (`fuse_plan`). Frozen reading (`verdict_2b`): G_DKKK <= 0.6 ms:
the torch scoring chain carries the in-situ excess; G_DKKK >= 1.0 ms: the excess is elsewhere in the block; between:
partial (fewer than 5 counting rounds: INVALID). Its fuse-2 DSA-bearing NEFFs compile cold in the warm-up (a running
neuronx-cc counts as progress for the stall watchdog; the job sizes --warm-stall-s for the compiles).

Warm-up: ("spec", 16, C) at the three buckets only (no self-test, no other shape), pass 0 (compile / load) largest
first, then pass 1; during pass 0 each region launch is followed by a CPU barrier (`SyncAfter`, in process), so the
ranks' skew inside a collective region is one NEFF load (the job's NEURON_RT_EXEC_TIMEOUT, 600 s, is below the
service's 3600 s).

The launcher reads every Neuron device's health first (exit 2 without running when neuron8-15 or this job's own chips
report an unhealthy component) and again at the end, keeps itself and the ranks off the agents' CPU cap, runs the 1 s
load sampler (DIR/hostload_1s.tsv) and the 32 rank processes (each in a fresh temp working directory, log
DIR/probe_rNN.log, records DIR/rank_NN.jsonl) with the service's rank environment (GLM_PROFILE=AGENTX_UC_C32, GLM_MTP =
the profile's k as the frontend sets it, one NEURON_RT_ROOT_COMM_ID for the world, NEURON_RT_EXEC_TIMEOUT from the
job's environment). It stops every rank when a spec shape's warm-up pass 0 runs past --warm-stall-s (330 s; the served
warm-up loads a cached spec shape in 85-110 s), when no rank log grows for --stall-s, past --timeout-s, or 120 s after
a rank failed. Rank 0's phase lines (tag ECHO_TAG) are echoed to the job's output. Writes DIR/result.json after every
round (rank 0: per-visit values, per-round gate, G table, verdict). With GLM_SERVICE_TEST_STUB=1 and --world 8: the
CPU plumbing only (stub engine and CPU stand-in regions)."""

from __future__ import annotations

import argparse
import functools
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

MOD = "merlin.serving.glm5_flash.bench.deep_premium_probe"
ROOT = str(Path(__file__).resolve().parents[4])
PROFILE = "AGENTX_UC_C32"
B = 16  # verify rows per DP group (4 requests x 4 rows, n = mtp_k + 1 = 4)
BUCKETS = (262144, 393216, 1048576)
VISITS = (262144, 1048576, 393216, 393216, 1048576, 262144)  # one round: ABBA over the buckets
HI, MID, LO = 1048576, 393216, 262144
REGIONS = ("prep", "KKK", "DKKK", "DK", "head", "combine", "mtp", "next")
NON_DSA = ("prep", "KKK", "head", "combine", "next")
DSA_LAYER = 3  # arm C / D's weights and arena (the first DKKK block's DSA layer)
A_ITERS = 10
A_SALT = 1  # arm A's tokens (fixed: every bucket and visit routes the same ids)
B_LAUNCHES = 20
B_CHAINS = 5
C_CALLS, C_WARM, C_INFLIGHT = 50, 5, 4
SITE_SEED = 36000
GATE_LINE = 1.0  # cores
GATE_WIN_S = 10.0
GATE_POLL_S = 10.0
GATE_SETTLE_S = 1.0  # the pre-window starts this long after the job went idle
GATE_MAX_WAIT_S = 600.0
GATE_LOG_S = 60.0
MIN_ROUNDS, TARGET_ROUNDS, MAX_ROUNDS = 5, 8, 14
CAP_CPUS = frozenset((25, 26, 27, 28, 121, 122, 123, 124))  # the agents' CPU cap: the job stays off it
HEALTH_GATE = tuple(range(8, 16))  # neuron8-15 (+ this job's own chips)
ECHO_TAG = "[job]"
PRED = dict(G_A=(17.1, 14.0, 20.0), G_A_mid=(6.5, 3.5, 9.5), G_DKKK=(1.2, 0.9, 1.5), G_DK=(1.2, None, None),
            G_mtp=(3.6, 2.7, 4.5), non_dsa=(0.0, -0.7, 0.7), G_C=(0.32, 0.25, 0.40), G_D=(0.32, 0.25, 0.40))
J58_G = {"A": 16.304, "B:DKKK": 1.003, "B:DK": 1.014, "B:mtp": 5.180, "C": 0.414, "D": 0.322}  # step 2a (main, unfused)
T0 = time.time()


# ---------------------------------------------------------------------------------------------- pure (CPU-tested)


def region_of(name: str) -> str | None:
    """A compiled-region name of the engine's spec iteration -> its arm-B region (None: not one of them)."""
    if name == "spec_prep":
        return "prep"
    if name in ("head", "combine"):
        return name
    if name.startswith("spec_mtp"):
        return "mtp"
    if name.startswith("spec_next"):
        return "next"
    if name.startswith("dblk_"):
        pat = name.split("_")[1]
        return pat if pat in ("KKK", "DKKK", "DK") else None
    return None


def visit_values(v: dict) -> dict:
    """One visit's record -> its statistics (ms): A (median of the iterations), B:<region> (median of the chains'
    per-launch times), Bmin:<region> (their minimum), C, D (pipelined per call)."""
    out = {"A": statistics.median(v["A_ms"])}
    for reg, chains in v["B_ms"].items():
        out[f"B:{reg}"] = statistics.median(chains)
        out[f"Bmin:{reg}"] = min(chains)
    for k in ("C", "D"):
        if v.get(f"{k}_ms") is not None:
            out[k] = v[f"{k}_ms"]
    return out


def round_values(visits: list[dict]) -> dict:
    """A round's visits -> {C: {key: the mean of the bucket's visits}}."""
    per: dict = {}
    for v in visits:
        for k, x in visit_values(v).items():
            per.setdefault(v["C"], {}).setdefault(k, []).append(x)
    return {C: {k: sum(xs) / len(xs) for k, xs in d.items()} for C, d in per.items()}


def g_stat(rounds: list[dict], key: str, hi: int = HI, lo: int = LO) -> float | None:
    """The median over the given rounds (round_values) of hi - lo for `key`."""
    ds = [r[hi][key] - r[lo][key] for r in rounds if key in r.get(hi, {}) and key in r.get(lo, {})]
    return statistics.median(ds) if ds else None


def summarize(visits: list[dict], rounds: list[dict], step: str = "2a") -> dict:
    """The G table and the step's frozen reading (`verdict`, `verdict_2b`) from rank 0's visit and round records."""
    counting = [r["round"] for r in rounds if r.get("counts")]
    rv = [round_values([v for v in visits if v["round"] == r]) for r in counting]
    rv = [x for x in rv if all(C in x for C in BUCKETS)]
    keys = sorted({k for x in rv for C in x for k in x[C]})
    G = {k: g_stat(rv, k) for k in keys}
    Gm = {k: g_stat(rv, k, MID, LO) for k in keys}
    per_round = [{k: round(x[HI][k] - x[LO][k], 4) for k in keys if k in x[HI] and k in x[LO]} for x in rv]
    bucket_med = {C: {k: statistics.median(xs) for k in keys if (xs := [x[C][k] for x in rv if k in x[C]])}
                  for C in BUCKETS}
    s = dict(counting_rounds=len(rv), rounds=len(rounds), G=G, G_mid=Gm, per_round_hi_lo=per_round,
             bucket_medians=bucket_med)
    s["non_dsa_sum"] = (sum(G[f"B:{r}"] for r in NON_DSA) if all(G.get(f"B:{r}") is not None for r in NON_DSA)
                        else None)
    s["non_dsa_sum_min"] = (sum(G[f"Bmin:{r}"] for r in NON_DSA) if all(G.get(f"Bmin:{r}") is not None
                                                                         for r in NON_DSA) else None)
    s["verdict"], s["conditions"] = (verdict_2b if step == "2b" else verdict)(s)
    return s


def verdict(s: dict) -> tuple[str, dict]:
    """profiler-deep's frozen reading -> (verdict, the conditions' values)."""
    G = s["G"]
    gA, gDKKK, gDK, gmtp = G.get("A"), G.get("B:DKKK"), G.get("B:DK"), G.get("B:mtp")
    gC, gD, nd = G.get("C"), G.get("D"), s.get("non_dsa_sum")
    c = dict(counting_rounds=s["counting_rounds"], G_A=gA)
    if s["counting_rounds"] < MIN_ROUNDS or gA is None or gA < 12.0:
        return "INVALID", c
    if None in (gDKKK, gDK, gmtp, gC, gD, nd):
        return "INCOMPLETE", c
    c.update(dkkk_minus_c=gDKKK - gC, non_dsa_sum=nd, c_minus_d=gC - gD,
             region_sum=10 * gDKKK + gDK + gmtp + nd, region_line=0.6 * gA)
    conf = gDKKK - gC >= 0.5 and nd <= 2.0 and gC - gD <= 0.15
    ref = []
    if 10 * gDKKK + gDK + gmtp + nd <= 0.6 * gA:
        ref.append("host or runtime")
    if nd >= 4.0:
        ref.append("other regions")
    if gC - gD >= 0.5:
        ref.append("collectives")
    c.update(confirmed=conf, refuted=ref)
    if conf and not ref:
        return "CONFIRMED", c
    if ref and not conf:
        return "REFUTED (" + ", ".join(ref) + ")", c
    if conf and ref:
        return "PARTIAL (CONFIRMED and REFUTED (" + ", ".join(ref) + ") both hold)", c
    return "PARTIAL", c


def verdict_2b(s: dict) -> tuple[str, dict]:
    """Step 2b's frozen reading (arms A and B on plan 9's c7f396bb at fuse 2): INVALID below MIN_ROUNDS counting
    rounds; G_DKKK <= 0.6 ms: the torch scoring chain carries the in-situ excess (fuse 2 removes it); G_DKKK >= 1.0 ms:
    the excess is elsewhere in the block; between: partial. -> (verdict, the values beside it, with j58's unfused G)."""
    G = s["G"]
    g = G.get("B:DKKK")
    c = dict(counting_rounds=s["counting_rounds"], G_DKKK=g, G_DK=G.get("B:DK"), G_mtp=G.get("B:mtp"), G_A=G.get("A"),
             non_dsa_sum=s.get("non_dsa_sum"), j58_unfused=J58_G)
    if s["counting_rounds"] < MIN_ROUNDS or g is None:
        return "INVALID", c
    if g <= 0.6:
        return "SCORING CHAIN (G_DKKK <= 0.6 ms: the torch scoring chain carries the excess)", c
    if g >= 1.0:
        return "ELSEWHERE (G_DKKK >= 1.0 ms: the excess is elsewhere in the block)", c
    return "PARTIAL (0.6 < G_DKKK < 1.0 ms)", c


def fuse_plan(buckets, cp: int = 8, n: int = 4) -> dict:
    """The CP decode site's static path at the verify block (B 16, n 4) per bucket from dsa's own gates at the
    engine's CP_FUSE (`cp_decode`): {C: {Pl, kern, level, qk, cp_fuse}}; level 2 with qk = the in-kernel scores."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    out = {}
    for C in buckets:
        Pl = dsa.cp_local_pages(C, cp) * dsa.PK_PAGE
        kern = bool(dsa.cp_select_uses_kernel(B, Pl, cp))
        lvl = int(dsa._fuse_level(None, kern, B, n))
        out[C] = dict(Pl=Pl, kern=kern, level=lvl, qk=bool(lvl >= 2 and dsa._qk_ok(B, n, Pl)), cp_fuse=int(dsa.CP_FUSE))
    return out


# ------------------------------------------------------------------------------------------------ host load


def read_hostload(path: Path, tail_bytes: int = 0) -> tuple[int, list[tuple]]:
    """The 1 s sampler's log -> (USER_HZ, [(t_wall, host busy ticks, job usage usec, cap busy ticks)])."""
    hz, rows = 100, []
    try:
        with open(path, "rb") as fh:
            cut = False
            if tail_bytes:
                fh.seek(0, 2)
                cut = fh.tell() > tail_bytes
                fh.seek(max(0, fh.tell() - tail_bytes))
            data = fh.read().decode(errors="replace").splitlines()[1 if cut else 0:]
    except OSError:
        return hz, rows
    for ln in data:
        if ln.startswith("#"):
            for part in ln.split():
                if part.startswith("hz="):
                    hz = int(part[3:])
            continue
        p = ln.split()
        if len(p) == 4:
            try:
                rows.append((float(p[0]), int(p[1]), int(p[2]), int(p[3])))
            except ValueError:
                continue
    return hz, rows


def window_load(rows, hz: int, t0: float, t1: float) -> dict | None:
    """Load (cores) between the samples bracketing [t0, t1]: host busy, the job's cgroup, outside = host - job (None
    when the job's usage is unknown), the cap CPUs. None without two samples."""
    if len(rows) < 2 or t1 <= t0:
        return None
    a = max((r for r in rows if r[0] <= t0), default=rows[0], key=lambda r: r[0])
    b = min((r for r in rows if r[0] >= t1), default=rows[-1], key=lambda r: r[0])
    dt = b[0] - a[0]
    if dt <= 0:
        return None
    host = (b[1] - a[1]) / hz / dt
    job = (b[2] - a[2]) / 1e6 / dt if a[2] >= 0 and b[2] >= 0 else None
    return dict(host_cores=round(host, 3), job_cores=None if job is None else round(job, 3),
                outside_cores=None if job is None else round(host - job, 3),
                cap_cores=round((b[3] - a[3]) / hz / dt, 3), span_s=round(dt, 2), t0=round(a[0], 2),
                t1=round(b[0], 2))


def pre_window(rows, hz: int, idle_from: float, now: float, win: float = GATE_WIN_S) -> dict | None:
    """The gate's pre-window: the load over the 1 s samples of [now - win, now], every one of them taken at least
    GATE_SETTLE_S after the job went idle (idle_from); None until such samples span win (- 0.5 s)."""
    lo = max(idle_from + GATE_SETTLE_S, now - win - 0.5)
    inside = [r for r in rows if lo <= r[0] <= now + 0.5]
    if len(inside) < 2 or inside[-1][0] - inside[0][0] < win - 0.5:
        return None
    return window_load(inside, hz, inside[0][0], inside[-1][0])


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


def proc_stat() -> tuple[int, int]:
    """/proc/stat -> (host busy ticks: user + nice + system + steal, the cap CPUs' busy ticks)."""
    host = cap = 0
    with open("/proc/stat") as fh:
        for ln in fh:
            if not ln.startswith("cpu"):
                break
            p = ln.split()
            user, nice, system, _idle, _iow, _irq, _sirq, steal = (int(x) for x in p[1:9])
            busy = user + nice + system + steal
            if p[0] == "cpu":
                host = busy
            elif int(p[0][3:]) in CAP_CPUS:
                cap += busy
    return host, cap


class Sampler(threading.Thread):
    """Every second, aligned -> `path`: wall time, host busy ticks, this job's cgroup usage (usec), cap busy ticks."""

    def __init__(self, path: Path, period: float = 1.0):
        super().__init__(daemon=True)
        self.path, self.period, self.stop_ev = path, period, threading.Event()

    def run(self):
        with open(self.path, "w") as fh:
            fh.write(f"# t_wall host_busy_ticks job_usage_usec cap_busy_ticks hz={os.sysconf('SC_CLK_TCK')} "
                     f"ncpu={os.cpu_count()} cap={sorted(CAP_CPUS)} period={self.period:g}\n")
            while not self.stop_ev.is_set():
                host, cap = proc_stat()
                fh.write(f"{time.time():.3f} {host} {job_usage_usec()} {cap}\n")
                fh.flush()
                self.stop_ev.wait(self.period - time.time() % self.period)


# ------------------------------------------------------------------------------------------------------ health


def read_health(root: str = "/sys/class/neuron_device") -> dict[int, str]:
    """{device index: its unhealthy_components text ('' = healthy)} of every Neuron device."""
    out = {}
    for d in sorted(Path(root).glob("neuron*"), key=lambda p: int(p.name[6:]) if p.name[6:].isdigit() else -1):
        if not d.name[6:].isdigit():
            continue
        try:
            txt = (d / "health_status" / "unhealthy_components").read_text()
        except OSError as exc:
            txt = f"<unreadable: {type(exc).__name__}>"
        out[int(d.name[6:])] = " ".join(txt.split())
    return out


def health_bad(h: dict[int, str], chips) -> list[int]:
    """The devices of `chips` that report an unhealthy component (or none at all: a missing device is not healthy)."""
    return sorted(c for c in set(chips) if h.get(c, "<missing>") != "")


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


def compiling() -> bool:
    """Is a neuronx-cc process running in this job (the lite backend's compile subprocesses)?"""
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                cmd = (p / "cmdline").read_bytes()
            except OSError:
                continue
            if b"neuronx-cc" in cmd or b"neuronx_cc" in cmd:
                return True
    return False


def pin_off_cap() -> list[int]:
    """Keep this process (and the ranks it spawns) off the agents' CPU cap."""
    cpus = sorted(os.sched_getaffinity(0) - CAP_CPUS)
    if cpus:
        os.sched_setaffinity(0, cpus)
    return cpus


def spawn(a, out: Path, comm_port: int) -> dict:
    """Run a.world rank processes (one core each, fresh temp working directories) -> {"rc", "stopped", "seconds"}.
    Stops every rank on a warm-up pass 0 past a.warm_stall_s (rank 0's WARM-BEGIN / WARM-END lines), a stall (no rank
    log grew for a.stall_s), past a.timeout_s, or 120 s after a rank exited non-zero."""
    port = _free_port()
    procs, logs = [], []
    cores = _cores(a.world)
    for r, core in enumerate(cores):
        env = dict(os.environ)
        env.update(GLM_PROFILE=PROFILE, NEURON_RT_NUM_CORES="1", NEURON_RT_VISIBLE_CORES=str(core), RANK=str(r),
                   WORLD_SIZE=str(a.world), LOCAL_RANK=str(r), LOCAL_WORLD_SIZE=str(a.world), MASTER_ADDR="127.0.0.1",
                   MASTER_PORT=str(port), NEURON_RT_ROOT_COMM_ID=f"127.0.0.1:{comm_port}", PYTHONUNBUFFERED="1",
                   PYTHONPATH=os.pathsep.join(filter(None, (ROOT, os.environ.get("PYTHONPATH")))))
        if os.environ.get("GLM_EXEC_BARRIER", "0") != "1":  # (the service's rank environment: frontend.py)
            env["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
        env.setdefault("NEURON_RT_EXEC_TIMEOUT", "3600")  # (the job's value when it sets one)
        env.setdefault("NEURON_LIBTORCH_COMPILATION_TIMEOUT", "7200")
        env.setdefault("NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS", "256")
        env.setdefault("OMP_NUM_THREADS", "4")
        wd = tempfile.mkdtemp(prefix=f"probe_r{r}_")
        lp = out / f"probe_r{r:02d}.log"
        argv = [sys.executable, "-m", MOD, "--worker", "--out", str(out), "--rank", str(r), "--world", str(a.world),
                "--port", str(port), "--t0", str(a.t0), "--time-end-s", str(a.time_end_s), "--rounds", str(a.rounds),
                "--max-rounds", str(a.max_rounds), "--gate-line", str(a.gate_line), "--gate-max-wait-s",
                str(a.gate_max_wait_s), "--step", a.step]
        with open(lp, "wb") as fh:
            procs.append(subprocess.Popen(argv, env=env, cwd=wd, stdin=subprocess.DEVNULL, stdout=fh,
                                          stderr=subprocess.STDOUT))
        logs.append(lp)
    say0(f"{a.world} ranks on cores {cores[0]}-{cores[-1]} (gloo {port}, NEURON_RT_ROOT_COMM_ID 127.0.0.1:{comm_port}, "
         f"NEURON_RT_EXEC_TIMEOUT {os.environ.get('NEURON_RT_EXEC_TIMEOUT', '3600 (default)')})")
    t0 = last = time.time()
    sizes, stopped, failed_at, echo_at, warm = None, None, None, 0, None
    while any(p.poll() is None for p in procs):
        time.sleep(2)
        s = [lp.stat().st_size if lp.exists() else 0 for lp in logs]
        if s != sizes:
            sizes, last = s, time.time()
        lines, echo_at = echo_lines(logs[0], echo_at)
        for ln in lines:
            print(f"[{time.time() - T0:8.1f}s] r0 {ln}", flush=True)
            if "WARM-BEGIN" in ln:
                warm = (ln.split("WARM-BEGIN", 1)[1].strip(), time.time())
            elif "WARM-END" in ln:
                warm = None
        bad = [r for r, p in enumerate(procs) if p.poll() not in (None, 0)]
        if bad and failed_at is None:
            failed_at = time.time()
        if failed_at is not None and time.time() - failed_at > 120:
            stopped = f"rank(s) {bad} exited non-zero"
        elif warm is not None and time.time() - warm[1] > a.warm_stall_s:
            stopped = (f"warm-up stall: {warm[0]} pass 0 past {a.warm_stall_s:.0f} s (neuronx-cc running: "
                       f"{compiling()})")
        elif time.time() - last > a.stall_s and not compiling():  # (a running neuronx-cc is progress)
            stopped = f"stall: no rank printed for {a.stall_s:.0f} s (neuronx-cc running: {compiling()})"
        elif time.time() - a.t0 > a.timeout_s:
            stopped = f"timeout: {a.timeout_s:.0f} s from the job start"
        if stopped:
            for p in procs:
                if p.poll() is None:
                    p.kill()
            break
    rc = [p.wait() for p in procs]
    for ln in echo_lines(logs[0], echo_at)[0]:
        print(f"[{time.time() - T0:8.1f}s] r0 {ln}", flush=True)
    secs = round(time.time() - t0, 1)
    say0(f"ranks done in {secs} s, rc {rc}{', STOPPED: ' + stopped if stopped else ''}")
    if stopped or any(rc):
        for r in sorted(set([0] + [r for r, c in enumerate(rc) if c])):
            print(f"  rank {r} last lines:", *[f"\n    {ln}" for ln in _tail(logs[r])], flush=True)
    return {"rc": rc, "stopped": stopped, "seconds": secs}


def say0(msg: str) -> None:
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


def launch(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cores = _cores(a.world)
    chips = sorted({c // 4 for c in cores})  # LNC2: 4 logical cores per Trainium2 chip
    h0 = read_health()
    say0(f"head {os.popen(f'git -C {ROOT} rev-parse HEAD 2>/dev/null').read().strip()} cores "
         f"{os.environ.get('NEURON_RT_VISIBLE_CORES')} chips {chips}; health before: "
         + " ".join(f"neuron{d}=[{t}]" for d, t in h0.items()))
    stub = os.environ.get("GLM_SERVICE_TEST_STUB") == "1"
    bad = [] if stub else health_bad(h0, set(HEALTH_GATE) | set(chips))
    (out / "health_before.json").write_text(json.dumps({str(k): v for k, v in h0.items()}, indent=1))
    if bad:
        say0(f"NOT RUNNING: unhealthy device(s) {bad} among neuron8-15 and this job's chips {chips}")
        return 2
    from merlin.serving.glm5_flash.service import settings as S

    mtp = S.apply_profile_mtp(PROFILE)  # the frontend's: GLM_MTP = the profile's k (3) unless set; the ranks inherit it
    comm = a.comm_port or S.COMM_PORTS[0]
    say0(f"job CPUs (off the cap): {len(pin_off_cap())}; GLM_MTP {mtp}")
    smp = Sampler(out / "hostload_1s.tsv")
    smp.start()
    try:
        run = spawn(a, out, comm)
    finally:
        smp.stop_ev.set()
    h1 = read_health()
    (out / "health_after.json").write_text(json.dumps({str(k): v for k, v in h1.items()}, indent=1))
    changed = {d: (h0.get(d), t) for d, t in h1.items() if h0.get(d) != t}
    say0("health after: " + " ".join(f"neuron{d}=[{t}]" for d, t in h1.items())
         + f"; changed: {changed if changed else 'none'}")
    res = out / "result.json"
    if res.exists():
        r = json.loads(res.read_text())
        s = r.get("summary") or {}
        say0(f"RESULT counting rounds {s.get('counting_rounds')} of {s.get('rounds')}; VERDICT {s.get('verdict')}")
    else:
        say0("RESULT none (rank 0 wrote no result.json)")
    return 4 if run["stopped"] or any(run["rc"]) else 0


# ---------------------------------------------------------------------------------------------------- rank side


def _init(a):
    """Rank side: the gloo world (CPU collectives) and a logger."""
    import datetime

    import torch
    import torch.distributed as dist

    torch.set_num_threads(int(os.environ.get("GLM_RANK_THREADS", "4")))
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{a.port}", rank=a.rank, world_size=a.world,
                            timeout=datetime.timedelta(hours=3))

    def log(*x):
        print(f"[{time.time() - a.t0:8.1f}s r{a.rank}]", *x, flush=True)

    log(f"core {os.environ.get('NEURON_RT_VISIBLE_CORES')} cwd {os.getcwd()} cpus {len(os.sched_getaffinity(0))}")
    return log


class Records:
    """One JSON line per record in DIR/rank_NN.jsonl (flushed: a stopped run keeps what it measured)."""

    def __init__(self, out: Path, rank: int):
        self.path, self.rank = out / f"rank_{rank:02d}.jsonl", rank
        self.path.write_text("")

    def __call__(self, kind: str, **kw):
        with open(self.path, "a") as fh:
            fh.write(json.dumps(dict(kind=kind, rank=self.rank, t=round(time.time(), 3), **kw), default=str) + "\n")


def _bcast(a, dist, value):
    box = [value if a.rank == 0 else None]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def _barrier(dist, torch) -> None:
    dist.all_reduce(torch.zeros(1))  # CPU barrier (gloo's dist.barrier() asks the neuron device: t512_union j11)


class Recorder:
    """Wraps one compiled region of the engine's table: keeps the arguments of its first call (and appends its name to
    `order` then), counts every call."""

    def __init__(self, fn, name: str, order: list):
        self.fn, self.name, self.order, self.first, self.calls = fn, name, order, None, 0

    def __call__(self, *args, **kw):
        out = self.fn(*args, **kw)
        self.calls += 1
        if self.first is None:
            self.first = (args, kw)
            self.order.append(self.name)
        return out


def record_regions(eng, plan_fn) -> tuple[dict, list]:
    """One fresh iteration with the engine's compiled-region table (`Engine._fn`, read by `Engine._compiled`) wrapped
    in process -> ({region: (fn, args, kwargs, name)} of each region's first call, [(name, calls)] in first-call
    order). The table is restored afterwards (the served functions themselves are untouched)."""
    order, wrapped = [], {}
    for name, fn in list(eng._fn.items()):
        if region_of(name) is not None:
            wrapped[name] = eng._fn[name] = Recorder(fn, name, order)
    try:
        eng.spec_read(eng.spec_launch(plan_fn()))
    finally:
        for name, w in wrapped.items():
            eng._fn[name] = w.fn
    got = {}
    for name in order:
        reg = region_of(name)
        if reg not in got:
            got[reg] = (wrapped[name].fn, *wrapped[name].first, name)
    return got, [(nm, wrapped[nm].calls) for nm in order]


class SyncAfter:
    """Warm-up pass 0: a CPU barrier after each region launch (every rank has loaded and enqueued the region before any
    rank loads the next one), so the ranks' skew inside a collective region is one NEFF load, not their sum (the job's
    NEURON_RT_EXEC_TIMEOUT, 600 s, is below the service's 3600 s)."""

    def __init__(self, fn, sync):
        self.fn, self.sync = fn, sync

    def __call__(self, *args, **kw):
        out = self.fn(*args, **kw)
        self.sync()
        return out


def sync_launches(eng, sync, on: bool) -> None:
    """Hook (on) / unhook the engine's region accessor `Engine._compiled` in process: every region it hands out is
    wrapped in SyncAfter (the compiled functions and the table stay the engine's)."""
    if not hasattr(eng, "_compiled"):
        return
    if on:
        orig = eng._compiled
        eng._compiled = lambda name, fn: SyncAfter(orig(name, fn), sync)
    else:
        eng.__dict__.pop("_compiled", None)


def _ag_local(x, cp):
    """The all-gather stand-in (plan 16 j52): cp copies concatenated along dim 0 (rank order)."""
    import torch

    return torch.cat([x] * cp, 0)


def _rs_local(x, cp, rank):
    """The reduce-scatter stand-in (plan 16 j52): this rank's slice along dim 0."""
    return x.reshape(cp, x.shape[0] // cp, *x.shape[1:])[rank]


def _site(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs):
    """The served CP decode site after the projections and the arena writes (`dsa.arena_forward` T == 1 on the
    CP-striped arena): B 16 rows, n 4 per request, unfused (fuse 0)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    return dsa.cp_decode(q, q, q_idx, wts, w, lat, pk, base_r, start, C, 4, ag, rs, cp, fuse=0)[0]


def site_inputs(Hl: int, rank: int, C: int):
    """Arm C / D's per-rank inputs (CPU): q [16, Hl, 256] bf16, q_idx [16, 32, 128] bf16, wts [16, 32] fp32 (seeded per
    rank), start int32 [16] = the warm-up form's positions (C - 4 .. C - 1 for each of the 4 requests)."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    g = torch.Generator().manual_seed(SITE_SEED + rank)
    q = (torch.randn(B, Hl, dsa.QK_DIM, generator=g) * 0.5).to(torch.bfloat16)
    q_idx = torch.randn(B, dsa.IDX_HEADS, dsa.IDX_DIM, generator=g).to(torch.bfloat16)
    wts = torch.rand(B, dsa.IDX_HEADS, generator=g) * 0.2
    start = torch.tensor([C - 4 + r for _ in range(B // 4) for r in range(4)], dtype=torch.int32)
    return q, q_idx, wts, start


def site_output_check(o) -> dict:
    """A site's output read on the host -> finite, shape, dtype. j56: the lite runtime refuses an eager dtype cast of a
    device tensor ("Expected self.dtype() == dst.dtype()"), so the output is copied to the host before the fp32 cast."""
    import torch

    h = o.cpu()
    return dict(finite=bool(torch.isfinite(h.float()).all()), shape=list(h.shape), dtype=str(h.dtype))


def prepare_sites(eng, rank: int, buckets, compile_fn, barrier, say, rec, coll=None) -> tuple[dict, dict, dict]:
    """Arm C / D's sites per bucket -> (fC, fD, dargs): the inputs on the engine's device (`site_inputs`, layer
    DSA_LAYER's weights and arena: base 0 + tp_rank), the compiled sites (C: every rank, with the engine's TP
    collectives, `coll` = (all-gather, reduce-scatter), default `engine._tp_gather` / `engine._tp_rs`; D: rank 0, the
    local stand-ins), each compiled and called once (a CPU barrier before each first call) and its output checked on
    the host (`site_output_check`)."""
    import torch

    from merlin.serving.glm5_flash.neuron import runtime as rt
    from merlin.serving.glm5_flash.neuron.ops import dsa

    L = DSA_LAYER
    assert eng.cfg.is_dsa(L), L
    cp = eng.cp
    assert cp == 8 and dsa.ARENA_CP == cp, (cp, dsa.ARENA_CP)
    if coll is None:
        from merlin.serving.glm5_flash.neuron.engine import engine as E

        coll = (E._tp_gather, E._tp_rs)
    w3 = eng.w[L]["attn"]
    Hl = w3["w_uk"].shape[0]
    base_r = torch.full((B,), eng.abase(0), dtype=torch.int32)
    ag_l = functools.partial(_ag_local, cp=cp)
    rs_l = functools.partial(_rs_local, cp=cp, rank=eng.tp_rank)
    fC, fD, dargs = {}, {}, {}
    for C in buckets:
        q, q_idx, wts, start = site_inputs(Hl, rank, C)
        dargs[C] = [t.to(eng.dev) for t in (q, q_idx, wts)] + [w3, eng.lat[L], eng.pk[L]] + [
            t.to(eng.dev) for t in (base_r, start)]
        fC[C] = compile_fn(functools.partial(_site, C=C, cp=cp, ag=coll[0], rs=coll[1]))
        if rank == 0:
            fD[C] = compile_fn(functools.partial(_site, C=C, cp=cp, ag=ag_l, rs=rs_l))
    for C in buckets:
        for arm in ("C", "D"):
            barrier()
            if arm == "D" and rank != 0:
                continue
            t1 = time.time()
            o = (fC if arm == "C" else fD)[C](*dargs[C])
            rt.wait(o)
            chk = site_output_check(o)
            rec("site_compile", arm=arm, C=C, seconds=round(time.time() - t1, 1), **chk)
            say(f"arm {arm} site at {C}: compile + first call {time.time() - t1:.1f} s, o {chk['shape']} "
                f"{chk['dtype']} finite {chk['finite']}")
    barrier()
    return fC, fD, dargs


def worker(a) -> None:
    import torch
    import torch.distributed as dist

    log = _init(a)
    out = Path(a.out)
    rec = Records(out, a.rank)
    from merlin.serving.glm5_flash.neuron import runtime as rt
    from merlin.serving.glm5_flash.service import settings as S
    from merlin.serving.glm5_flash.service import worker as W

    def say(*x):  # a phase line (rank 0's: echoed to the job's output)
        log(ECHO_TAG, *x)

    stub = S.stub_enabled()
    ecfg = S.engine_config(world=a.world) if stub else S.engine_config()
    assert S.profile().name == PROFILE and ecfg.world == a.world and ecfg.spec_n == 4 and B in ecfg.spec_rows, \
        (S.profile().name, ecfg.world, a.world, ecfg.spec_n, ecfg.spec_rows)
    assert all(C in ecfg.spec_buckets for C in BUCKETS), (ecfg.spec_buckets, BUCKETS)
    cfgd = ecfg.to_dict() if hasattr(ecfg, "to_dict") else {}
    rec("config", profile=PROFILE, ecfg=cfgd, stub=stub, env={k: os.environ.get(k) for k in (
        "NEURON_RT_VISIBLE_CORES", "NEURON_RT_ROOT_COMM_ID", "NEURON_RT_EXEC_TIMEOUT", "GLM_PROFILE")})
    if a.rank == 0:
        say(f"profile {PROFILE}: world {ecfg.world} tp {ecfg.tp} dp {ecfg.dp}, spec rows {ecfg.spec_rows} n "
            f"{ecfg.spec_n}, arena {getattr(ecfg, 'arena_tokens', 0)} x cp {getattr(ecfg, 'arena_cp', 1)}, dsa_cp_fuse "
            f"{getattr(ecfg, 'dsa_cp_fuse', 0)}{' (STUB)' if stub else ''}")
    t0 = time.time()
    eng = W.build_engine(ecfg, a.rank, a.world, log)
    if hasattr(eng, "alloc_pools"):
        eng.alloc_pools()
    W._release(log, "pools")
    if a.rank == 0:
        say(f"engine and pools in {time.time() - t0:.0f} s")
    rec("engine", seconds=round(time.time() - t0, 1))
    arms = "AB" if a.step == "2b" else "ABCD"
    if not stub:  # the CP decode site's path at each bucket (step 2b: plan 9's fuse 2 with the in-kernel scores)
        fp = fuse_plan(BUCKETS)
        rec("fuse_plan", step=a.step, plan={str(C): v for C, v in fp.items()})
        if a.rank == 0:
            say(f"step {a.step}, arms {arms}; CP decode site at B {B} n 4: " + "; ".join(
                f"{C // 1024}k Pl {v['Pl']} level {v['level']} in-kernel scores {v['qk']}" for C, v in fp.items()))
        if a.step == "2b" and not all(v["level"] == 2 and v["qk"] for v in fp.values()):
            raise RuntimeError(f"step 2b needs fuse 2 with the in-kernel scores at every bucket: {fp}")

    def plan(C, salt):
        return W.spec_full_plan(ecfg, B, C, salt=salt)

    # 1. warm-up: ("spec", 16, C) only, pass 0 (compile / load; the launcher bounds it) then pass 1, largest first
    for rep in (0, 1):
        for C in sorted(BUCKETS, reverse=True):
            if rep == 0 and not stub:
                W._release_quiet()
            if rep == 0 and a.rank == 0:
                say(f"WARM-BEGIN spec {B}x{C}")
            t1 = time.perf_counter()
            sync_launches(eng, functools.partial(_barrier, dist, torch), rep == 0)
            try:
                h = eng.spec_launch(plan(C, rep))
            finally:
                sync_launches(eng, None, False)
            if tuple(h.shape) != ("spec", B, C):
                raise RuntimeError(f"launched {h.shape}, expected spec {B}x{C}")
            eng.spec_read(h)
            dt = (time.perf_counter() - t1) * 1e3
            rec("warm", C=C, rep=rep, ms=round(dt, 2))
            if a.rank == 0:
                say(f"{'WARM-END ' if rep == 0 else 'warm '}spec {B}x{C} pass {rep}: {dt:.1f} ms")
    # 2. arm B's region arguments per bucket (one recorded iteration each)
    regs, fC, fD, dargs = {}, {}, {}, {}
    if stub:
        regs = {C: stub_regions(C) for C in BUCKETS}
    else:
        for C in BUCKETS:
            got, calls = record_regions(eng, functools.partial(plan, C, A_SALT))
            missing = [r for r in REGIONS if r not in got]
            rec("regions", C=C, names={r: got[r][3] for r in got}, calls=calls, missing=missing)
            if a.rank == 0:
                say(f"regions at {C}: {[(nm, n) for nm, n in calls]}" + (f"; MISSING {missing}" if missing else ""))
            if missing:
                raise RuntimeError(f"arm B: regions {missing} not called at {C}")
            regs[C] = {r: got[r][:3] for r in REGIONS}
    # 3. arm C / D's sites: compile (first call) per bucket, every rank (C) / rank 0 (D), CPU barrier before each
    if "C" not in arms:
        fC = fD = dargs = {C: None for C in BUCKETS}
    elif stub:
        for C in BUCKETS:
            fC[C], fD[C], dargs[C] = stub_site(C)
    else:
        assert eng.cp == ecfg.tp, (eng.cp, ecfg.tp)
        fC, fD, dargs = prepare_sites(eng, a.rank, BUCKETS, rt.compile, functools.partial(_barrier, dist, torch),
                                      say if a.rank == 0 else (lambda *x: None), rec)
        W._release(log, "site compiles")
    # 4. the timed rounds
    hl1 = out / "hostload_1s.tsv"
    visits, rounds = [], []
    n_count, r = 0, 0
    if a.rank == 0:
        say(f"timed phase: rounds of {len(VISITS)} visits {[C // 1024 for C in VISITS]}k, arms A ({A_ITERS} iterations)"
            f", B ({len(REGIONS)} regions x {B_CHAINS} chains x {B_LAUNCHES} launches)"
            f"{', C, D' if 'C' in arms else ' (step 2b: no C, D)'}; gate: pre-window "
            f"{GATE_WIN_S:g} s outside <= {a.gate_line:g} core (poll {GATE_POLL_S:g} s, wait <= "
            f"{a.gate_max_wait_s:g} s); "
            f"until {a.rounds} count (max {a.max_rounds}, no round past {a.time_end_s:.0f} s)")
    idle_from = time.time()
    while True:
        stop = _bcast(a, dist, n_count >= a.rounds or r >= a.max_rounds or time.time() - a.t0 > a.time_end_s)
        if stop:
            break
        g = gate(a, hl1, dist, say, idle_from)
        tr0 = time.time()
        for vi, C in enumerate(VISITS):
            v = visit(a, eng, C, regs[C], fC[C], fD.get(C), dargs[C], plan, rt, dist, torch)
            v.update(round=r, visit=vi, C=C)
            rec("visit", **v)
            if a.rank == 0:
                visits.append(v)
                vv = visit_values(v)
                say(f"round {r} visit {vi} {C // 1024}k: A {vv['A']:.2f} ms | B " + " ".join(
                    f"{reg} {vv[f'B:{reg}']:.3f}" for reg in REGIONS) + f" | C {vv.get('C', float('nan')):.3f} D "
                    f"{vv.get('D', float('nan')):.3f}")
        tr1 = time.time()
        idle_from = time.time()
        rr = None
        if a.rank == 0:
            hz, rows = read_hostload(hl1, tail_bytes=1 << 16)
            inwin = window_load(rows, hz, tr0, tr1)
            counts = bool(g["quiet"])
            rr = dict(round=r, counts=counts, gate_wait_s=g["waited_s"], pre=g["pre"], in_window=inwin,
                      t0=round(tr0, 2), t1=round(tr1, 2))
            rounds.append(rr)
            say(f"round {r}: {'COUNTS' if counts else 'does NOT count'} (pre-window outside "
                f"{(g['pre'] or {}).get('outside_cores')} cores after {g['waited_s']:.0f} s; in-window outside "
                f"{(inwin or {}).get('outside_cores')} (information)); {tr1 - tr0:.0f} s")
            _write_result(out, a, visits, rounds, final=False)
        rr = _bcast(a, dist, rr)
        rec("round", **rr)
        n_count += int(rr["counts"])
        r += 1
    if a.rank == 0:
        s = _write_result(out, a, visits, rounds, final=True)
        G = s["G"]
        for key in ["A"] + [f"B:{x}" for x in REGIONS] + [k for k in ("C", "D") if k in arms]:
            say(f"RESULT G {key}: 1M-262k {_f(G.get(key))} ms, 393k-262k {_f(s['G_mid'].get(key))} ms"
                + (f" (min-chain {_f(G.get('Bmin:' + key[2:]))})" if key.startswith("B:") else ""))
        say(f"RESULT non-DSA sum of G {_f(s['non_dsa_sum'])} ms (min-chain {_f(s['non_dsa_sum_min'])}); counting "
            f"rounds {s['counting_rounds']} of {s['rounds']}")
        say(f"VERDICT {s['verdict']}: {json.dumps(s['conditions'], default=str)}")
    _barrier(dist, torch)
    rec("done")
    if a.rank == 0:
        say("done")


def _f(x) -> str:
    return "None" if x is None else f"{x:.3f}"


def _write_result(out: Path, a, visits: list, rounds: list, final: bool) -> dict:
    s = summarize(visits, rounds, a.step)
    res = dict(final=final, predictions=PRED, buckets=BUCKETS, visits_order=VISITS, regions=REGIONS, non_dsa=NON_DSA,
               gate_line=a.gate_line, gate_max_wait_s=a.gate_max_wait_s, summary=s, rounds=rounds, visits=visits)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    return s


def gate(a, hl1: Path, dist, say, idle_from: float) -> dict:
    """The quiet gate (rank 0 decides, every rank leaves together): wait until the pre-window (`pre_window`) shows
    outside <= a.gate_line (GATE_LINE), polling every GATE_POLL_S, at most a.gate_max_wait_s (GATE_MAX_WAIT_S) ->
    {"quiet", "pre", "waited_s"}."""
    res = None
    if a.rank == 0:
        t0 = told = time.time()
        pre, quiet = None, False
        while True:
            now = time.time()
            hz, rows = read_hostload(hl1, tail_bytes=1 << 13)
            pre = pre_window(rows, hz, idle_from, now)
            if pre is not None and pre["outside_cores"] is not None and pre["outside_cores"] <= a.gate_line:
                quiet = True
                break
            if now - t0 >= a.gate_max_wait_s:
                break
            if pre is None:  # not enough idle samples yet
                time.sleep(0.5)
                continue
            if now - told >= GATE_LOG_S:
                say(f"quiet gate: waited {now - t0:.0f} s, pre-window outside {pre['outside_cores']} cores > "
                    f"{a.gate_line:g}")
                told = now
            time.sleep(GATE_POLL_S)
        res = dict(quiet=quiet, pre=pre, waited_s=round(time.time() - t0, 1))
    return _bcast(a, dist, res)


def visit(a, eng, C, regs, fc, fd, dargs, plan, rt, dist, torch) -> dict:
    """One bucket visit, arms A, B, C, D (this rank's times, ms)."""
    gc.collect()
    gc.freeze()
    gc.disable()
    try:
        _barrier(dist, torch)
        A = []
        for _ in range(A_ITERS):
            p = plan(C, A_SALT)
            t1 = time.perf_counter()
            eng.spec_read(eng.spec_launch(p))
            A.append(round((time.perf_counter() - t1) * 1e3, 4))
        Bm = {}
        for reg in REGIONS:
            fn, args, kw = regs[reg]
            chains = []
            for _ in range(B_CHAINS):
                _barrier(dist, torch)
                t1 = time.perf_counter()
                outs = [fn(*args, **kw) for _ in range(B_LAUNCHES)]
                rt.wait(outs[-1])
                chains.append(round((time.perf_counter() - t1) * 1e3 / B_LAUNCHES, 5))
                del outs
            Bm[reg] = chains
        tc = td = None
        if fc is not None:  # (step 2b: arms A and B only)
            _barrier(dist, torch)
            tc = rt.bench(fc, *dargs, iters=C_CALLS, warm=C_WARM, inflight=C_INFLIGHT)
            _barrier(dist, torch)
            td = rt.bench(fd, *dargs, iters=C_CALLS, warm=C_WARM, inflight=C_INFLIGHT) if a.rank == 0 else None
        _barrier(dist, torch)
    finally:
        gc.enable()
        gc.unfreeze()
    return dict(A_ms=A, B_ms=Bm, C_ms=None if tc is None else round(tc.pipelined_ms, 5),
                C_lat_ms=None if tc is None else round(tc.latency_ms, 5),
                D_ms=None if td is None else round(td.pipelined_ms, 5),
                D_lat_ms=None if td is None else round(td.latency_ms, 5))


# ------------------------------------------------------------------------------- the CPU stub's stand-ins (plumbing)


def stub_regions(C: int) -> dict:
    """GLM_SERVICE_TEST_STUB=1: CPU stand-ins for the eight regions (a matmul sized by the bucket for the DSA ones)."""
    import torch

    def f(x, k):
        for _ in range(k):
            x = torch.tanh(x @ x)
        return x

    x = torch.randn(64, 64)
    k = 1 + C // 262144
    return {r: (f, (x, k if r in ("DKKK", "DK", "mtp") else 1), {}) for r in REGIONS}


def stub_site(C: int):
    import torch

    def site(x, k):
        for _ in range(k):
            x = torch.tanh(x @ x)
        return x

    return site, site, [torch.randn(64, 64), 1 + C // 524288]


# ---------------------------------------------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR") or ".")
    ap.add_argument("--world", type=int, default=32)
    ap.add_argument("--t0", type=float, default=None, help="the job's start (epoch s; default: now)")
    ap.add_argument("--rounds", type=int, default=TARGET_ROUNDS, help="stop once this many rounds count")
    ap.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    ap.add_argument("--time-end-s", type=float, default=4200.0, help="no round starts past this (s from --t0)")
    ap.add_argument("--timeout-s", type=float, default=5100.0, help="the launcher stops the ranks past this")
    ap.add_argument("--warm-stall-s", type=float, default=330.0, help="a spec shape's warm-up pass 0 bound")
    ap.add_argument("--stall-s", type=float, default=900.0, help="no rank log growth for this long: stop")
    ap.add_argument("--comm-port", type=int, default=None, help="NEURON_RT_ROOT_COMM_ID port (default: the service's)")
    ap.add_argument("--gate-line", type=float, default=GATE_LINE, help="the frozen quiet line (cores; CPU dry runs)")
    ap.add_argument("--gate-max-wait-s", type=float, default=GATE_MAX_WAIT_S, help="(CPU dry runs only)")
    ap.add_argument("--step", choices=("2a", "2b"), default="2a",
                    help="2a: arms A-D and profiler-deep's reading; 2b: arms A and B at fuse 2 and its own reading")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.t0 = a.t0 or T0
    if a.worker:
        worker(a)
        return 0
    return launch(a)


if __name__ == "__main__":
    sys.exit(main())
