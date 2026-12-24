"""glm-agentx-uc-c32 plan 10: the device probe of the prefill-only replica (AGENTX_UC_PD_PREFILL; 32 cores = one
replica). Device only (Trainium2, LNC2).

    python -m merlin.serving.glm5_flash.bench.pd_prefill_probe --out DIR

One 32-rank engine of the prefill-only profile (decode_layout "pd_prefill": TP8 x DP4, EP32, the CP-8 arena at 90
pages per rank, 8 request slots and 16 KDA snapshot slots per DP group, the MTP layer's caches filled per chunk), each
rank in a fresh temp working directory (neuronx-cc writes its log there) with its log DIR/probe_rNN.log, following
the service's rank startup (`worker.main`): the engine, the startup self-tests (the service's own list, with
dsa_union_t at 2048 x 262,144 and dsa_union_seg at 2048 x 1M), the request pools, the warm-up of every warm shape
(2048 x {32k .. 1M}, 512 x {131k .. 1M}: pass 0 compiles / loads, pass 1 is timed), the determinism cases, then
--reps more timed passes over every shape (rounds in the warm-up's order) at 4 busy groups (the warm-up's step: the
bucket's deepest chunk on scratch slot 0 in every DP group), then the free-HBM probe (GLM_FREE_HBM_PROBE=1: allocate
until refused, `worker.free_hbm_probe`).

Host load: rank 0 samples /proc/stat and this container's cgroup CPU usage around every prefill step: outside load =
the host's busy (user + nice + system + steal) minus the container's own usage, and the busy of the capped CPUs
25-28,121-124 (where other agents' CPU work runs), both in CPU-% (100 = one CPU busy for the step). The launcher
pins itself, and so every rank, off those CPUs.

A watchdog stops the ranks when no rank log grew for --selftest-stall-s seconds until rank 0 logged its startup
self-tests' verdict ("SELFTEST all"), for --stall-s after it (the warm-up's cold compiles: one shape's compile and
load), past --timeout-s, or 120 s after a rank exited non-zero. Writes DIR/pd_prefill_probe.json; prints the step
table against plan 10's lines (RESULT lines) and exits 0 when the probe ran to the end (the verdict is the reader's),
4 when it stopped early."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MOD = "merlin.serving.glm5_flash.bench.pd_prefill_probe"
ROOT = str(Path(__file__).resolve().parents[4])
PROFILE = "AGENTX_UC_PD_PREFILL"
CAP_CPUS = frozenset((25, 26, 27, 28, 121, 122, 123, 124))  # the campaign's agent CPU cap (kept free of this job)
COMM_PORT = 62500  # NEURON_RT_ROOT_COMM_ID (outside the ephemeral range; not the service's 61500 / 63500)
# plan 10's lines (ms, 4 busy groups): the deep 2048-row steps' go (1.4 x the model's central estimates) and kill
GO_MS = {"2048x262144": 1130.0, "2048x393216": 1275.0, "2048x524288": 1420.0, "2048x1048576": 1945.0}
CENTRAL_MS = {"2048x262144": 805.0, "2048x393216": 910.0, "2048x524288": 1013.0, "2048x1048576": 1389.0}
KILL_1M_MS = 2500.0
# controls: j16's warm-up pass 1 (AGENTX_UC_C32), within +-5%
CONTROL_MS = {"512x262144": 373.0, "512x393216": 444.0, "512x524288": 505.0, "512x1048576": 756.0,
              "2048x131072": 642.0, "2048x196608": 681.0}
CONTROL_TOL = 0.05
FREE_GO_GIB = 2.25
FREE_CAP_GIB = 1.2
MARGIN_GIB = 0.5
BASE_PAGES = 90
T0 = time.time()


# ------------------------------------------------------------------------------------------------- host sampling


def cgroup_stat_path() -> str | None:
    """This process's cgroup v2 cpu.stat: /sys/fs/cgroup + the path of /proc/self/cgroup's "0::" line (a host cgroup
    namespace: the container's own directory, not the root's), else /sys/fs/cgroup/cpu.stat (a private namespace's
    root is the container)."""
    try:
        for ln in Path("/proc/self/cgroup").read_text().splitlines():
            idx, _, path = ln.strip().split(":", 2)
            if idx == "0":
                p = "/sys/fs/cgroup" + path.rstrip("/") + "/cpu.stat"
                if os.path.exists(p):
                    return p
    except (OSError, ValueError):
        pass
    return "/sys/fs/cgroup/cpu.stat" if os.path.exists("/sys/fs/cgroup/cpu.stat") else None


CG_STAT = cgroup_stat_path()


def _cgroup_usage_s() -> float | None:
    """This container's CPU usage (s): cgroup v2 cpu.stat usage_usec (`CG_STAT`), else v1 cpuacct.usage (ns)."""
    try:
        for ln in Path(CG_STAT).read_text().splitlines() if CG_STAT else ():
            k, _, v = ln.partition(" ")
            if k == "usage_usec":
                return int(v) / 1e6
    except OSError:
        pass
    for p in ("/sys/fs/cgroup/cpuacct/cpuacct.usage", "/sys/fs/cgroup/cpu,cpuacct/cpuacct.usage"):
        try:
            return int(Path(p).read_text()) / 1e9
        except (OSError, ValueError):
            continue
    return None


def _proc_stat() -> tuple[int, int]:
    """(host busy ticks, capped CPUs' busy ticks): user + nice + system + steal of /proc/stat's aggregate line and of
    the CAP_CPUS lines (irq / softirq / iowait / idle excluded; guest time is inside user)."""
    host = cap = 0
    with open("/proc/stat") as fh:
        for ln in fh:
            if not ln.startswith("cpu"):
                break
            f = ln.split()
            busy = int(f[1]) + int(f[2]) + int(f[3]) + (int(f[8]) if len(f) > 8 else 0)
            if f[0] == "cpu":
                host = busy
            elif int(f[0][3:]) in CAP_CPUS:
                cap += busy
    return host, cap


class HostSampler:
    """Snapshots around a step -> outside load and capped-CPU busy over it, in CPU-% (USER_HZ ticks)."""

    def __init__(self):
        self.hz = os.sysconf("SC_CLK_TCK")

    def snap(self) -> tuple:
        h, c = _proc_stat()
        return time.perf_counter(), h, c, _cgroup_usage_s()

    def delta(self, a: tuple, b: tuple) -> dict:
        wall = max(b[0] - a[0], 1e-6)
        host_s = (b[1] - a[1]) / self.hz
        own_s = None if a[3] is None or b[3] is None else b[3] - a[3]
        return dict(wall_s=round(wall, 4), host_busy_pct=round(100 * host_s / wall, 1),
                    job_pct=None if own_s is None else round(100 * own_s / wall, 1),
                    outside_pct=None if own_s is None else round(100 * (host_s - own_s) / wall, 1),
                    cap_busy_pct=round(100 * (b[2] - a[2]) / self.hz / wall, 1))


def instrument(eng, sampler: HostSampler, rec: list, state: dict) -> None:
    """Rank 0: wrap eng.prefill_launch / eng.collect so every prefill step appends {phase, shape, host load} to rec
    (the snapshot before the launch, the one after the collect returned)."""
    launch, collect = eng.prefill_launch, eng.collect
    pending = {}

    def prefill_launch(items, *a, **k):
        s0 = sampler.snap()
        h = launch(items, *a, **k)
        pending[id(h)] = (s0, tuple(h.shape))
        return h

    def collect_(h, *a, **k):
        out = collect(h, *a, **k)
        p = pending.pop(id(h), None)
        if p is not None:
            d = sampler.delta(p[0], sampler.snap())
            rec.append(dict(phase=state["phase"], shape=f"{p[1][1]}x{p[1][2]}", **d))
        return out

    eng.prefill_launch, eng.collect = prefill_launch, collect_


# ------------------------------------------------------------------------------------------------------ rank side


def _init(a):
    import datetime

    import torch
    import torch.distributed as dist

    torch.set_num_threads(int(os.environ.get("GLM_RANK_THREADS", "4")))
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{a.port}", rank=a.rank, world_size=a.world,
                            timeout=datetime.timedelta(hours=6))

    def log(*x):
        print(f"[{time.time() - T0:8.1f}s r{a.rank}]", *x, flush=True)

    aff = sorted(os.sched_getaffinity(0))
    log(f"core {os.environ.get('NEURON_RT_VISIBLE_CORES')} cwd {os.getcwd()} affinity {aff[:4]}.. ({len(aff)} CPUs, "
        f"cap excluded: {not (set(aff) & CAP_CPUS)}); job cgroup {CG_STAT}")
    return log


def rank_worker(a) -> None:
    import torch
    import torch.distributed as dist

    log = _init(a)
    from merlin.serving.glm5_flash.service import selftest
    from merlin.serving.glm5_flash.service import settings as S
    from merlin.serving.glm5_flash.service import worker as W
    from merlin.serving.glm5_flash.service.scheduler import PrefillChunk

    ecfg = S.engine_config()
    assert ecfg.pd_prefill and ecfg.world == a.world and ecfg.mtp_fill, ecfg
    stub = S.stub_enabled()  # (GLM_SERVICE_TEST_STUB=1: the CPU stub engine, the probe's plumbing only)
    t_start = time.time()
    log(f"building engine (rank {a.rank} of {ecfg.world}): {ecfg.to_dict()}")
    eng = W.build_engine(ecfg, a.rank, ecfg.world, log)
    t_eng = time.time()
    st = selftest.run_engine(eng, a.rank, ecfg.world, log, None, stub=stub, release=None if stub else W._release_quiet)
    W._release(log, "self-test")
    if hasattr(eng, "alloc_pools"):
        eng.alloc_pools()
    t_st = time.time()
    page_b, snap_b = eng.host_unit_bytes() if hasattr(eng, "host_unit_bytes") else (0, 0)
    wb, pb = getattr(eng, "weight_bytes", None) or 0, getattr(eng, "pool_bytes", None) or 0
    log(f"pools: {pb / 1e9:.3f} GB; weights {wb / 1e9:.3f} GB; host units: page {page_b} B, KDA snapshot {snap_b} B; "
        f"kda_slots {ecfg.kda_slots}, snapshots {ecfg.kda_snaps}")
    rec, state = [], {"phase": "warmup"}
    if a.rank == 0:
        instrument(eng, HostSampler(), rec, state)
    warmed, timing = W.warmup(eng, ecfg, None, log)
    t_warm = time.time()
    state["phase"] = "determinism"
    if not stub:
        W._release_quiet()
    det = selftest.run_determinism(eng, ecfg, a.rank, log, None, combine=W.replica_failures,
                                   gather=W.replica_gather, admit=eng.on_admit if stub else None, stub=stub,
                                   fb=W.pipeline_launcher(eng))
    shapes = [sh for sh in S.warm_shapes(ecfg) if sh[0] == "prefill"]
    assert len(shapes) == len(S.warm_shapes(ecfg)), S.warm_shapes(ecfg)  # (the prefill-only layout: prefill only)
    reps = {f"{X}x{C}": [] for _, X, C in shapes}
    for r in range(a.reps):  # rounds in the warm-up's order (deepest first), the warm-up's step
        state["phase"] = f"rep{r + 1}"
        for _, X, C in shapes:
            ids = [(1000 + 7919 * i) % 150000 for i in range(X)]
            st0 = C - X
            if ecfg.prefill_shape([(st0, X)]) != (X, C):
                st0 = C - max(ecfg.prefill_buckets)
            t1 = time.perf_counter()
            h = eng.prefill_launch([PrefillChunk(0, st0, ids) for _ in range(ecfg.pgroups)])
            if tuple(h.shape) != ("prefill", X, C):
                raise RuntimeError(f"launched {h.shape}, expected prefill {X}x{C}")
            eng.collect(h)
            dt = (time.perf_counter() - t1) * 1e3
            reps[f"{X}x{C}"].append(round(dt, 2))
            log(f"rep {r + 1}/{a.reps}: prefill {X}x{C}: {dt:.1f} ms")
    state["phase"] = "done"
    W._release(log, "timed passes")
    free = W.free_hbm_probe(eng, log)
    dist.all_reduce(torch.zeros(1))  # every rank done
    mine = dict(rank=a.rank, free_hbm_gib=free, weight_bytes=wb, pool_bytes=pb,
                page_bytes=page_b, snap_bytes=snap_b, warm_ms=timing, reps_ms=reps,
                seconds=dict(engine=round(t_eng - t_start, 1), selftest=round(t_st - t_eng, 1),
                             warmup=round(t_warm - t_st, 1), total=round(time.time() - t_start, 1)))
    allr = [None] * a.world
    dist.all_gather_object(allr, mine)
    if a.rank == 0:
        out = dict(profile=PROFILE, ecfg=ecfg.to_dict(), warm_shapes=[list(s) for s in S.warm_shapes(ecfg)],
                   selftest=st, determinism=det, ranks=allr, steps_rank0=rec)
        (Path(a.out) / "pd_prefill_probe_ranks.json").write_text(json.dumps(out, indent=1, default=str))
    log("done")


# -------------------------------------------------------------------------------------------------------- launcher


def _cores(n: int) -> list[int]:
    v = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    out = []
    for part in filter(None, v.replace(" ", "").split(",")):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    out = out or list(range(n))
    if len(out) < n:
        raise SystemExit(f"{n} ranks need {n} cores, NEURON_RT_VISIBLE_CORES={v!r}")
    return out[:n]


def _tail(p: Path, n: int = 8) -> list[str]:
    try:
        return p.read_text(errors="replace").splitlines()[-n:]
    except OSError:
        return []


def pin_off_cap() -> list[int]:
    """Pin this process (and so its children) off CAP_CPUS -> the CPUs kept."""
    cpus = set(os.sched_getaffinity(0))
    keep = cpus - CAP_CPUS
    if keep and keep != cpus:
        os.sched_setaffinity(0, keep)
    return sorted(os.sched_getaffinity(0))


def rank_env(r: int, n: int, core: int, master: int, comm_port: int) -> dict:
    """The service's rank environment (`frontend._spawn_all` / `Replica.spawn`) for rank r of this probe."""
    from merlin.serving.glm5_flash.service import settings as S

    env = dict(os.environ)
    env[S.PROFILE_ENV] = PROFILE
    if os.environ.get("GLM_EXEC_BARRIER", "0") != "1":
        env["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
    env["NEURON_RT_EXEC_TIMEOUT"] = str(max(S.EXEC_TIMEOUT_S, int(os.environ.get("NEURON_RT_EXEC_TIMEOUT", "0") or 0)))
    env.setdefault("NEURON_LIBTORCH_COMPILATION_TIMEOUT", "7200")
    env.setdefault("NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS", "256")
    env.setdefault("OMP_NUM_THREADS", "4")
    env["GLM_FREE_HBM_PROBE"] = "1"
    env.update(NEURON_RT_NUM_CORES="1", NEURON_RT_VISIBLE_CORES=str(core), LOCAL_RANK=str(r), LOCAL_WORLD_SIZE=str(n),
               RANK=str(r), WORLD_SIZE=str(n), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(master),
               NEURON_RT_ROOT_COMM_ID=f"127.0.0.1:{comm_port}", PYTHONUNBUFFERED="1",
               PYTHONPATH=os.pathsep.join(filter(None, (ROOT, os.environ.get("PYTHONPATH")))))
    return env


def spawn(n: int, argv: list[str], out: Path, comm_port: int, selftest_stall_s: float, stall_s: float,
          timeout_s: float) -> dict:
    """Run the n rank processes (argv + --rank r --world n --port P), one core each, each in a fresh temp working
    directory -> {"rc", "stopped", "seconds", "phases"}. Kills every rank on a stall (no rank log grew for
    selftest_stall_s before rank 0 logged "SELFTEST all", stall_s after), past timeout_s, or 120 s after a rank exited
    non-zero (the others would wait in a collective)."""
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        master = s.getsockname()[1]
    procs, logs = [], []
    for r, core in enumerate(_cores(n)):
        wd = tempfile.mkdtemp(prefix=f"probe_r{r}_")
        lp = out / f"probe_r{r:02d}.log"
        with open(lp, "wb") as fh:
            procs.append(subprocess.Popen([sys.executable, "-m", MOD, *argv, "--rank", str(r), "--world", str(n),
                                           "--port", str(master)], env=rank_env(r, n, core, master, comm_port),
                                          cwd=wd, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT))
        logs.append(lp)
    print(f"[{time.time() - T0:8.1f}s] {n} ranks on cores {_cores(n)[0]}-{_cores(n)[-1]} (gloo {master}, root comm "
          f"{comm_port})", flush=True)
    t0 = last = time.time()
    sizes, stopped, failed_at, phases, pos0 = None, None, None, {}, 0
    marks = {"selftest_done": "SELFTEST all ", "warm_done": "SELFTEST determinism: all", "free_hbm": "free HBM probe:"}
    while any(p.poll() is None for p in procs):
        time.sleep(5)
        s = [lp.stat().st_size if lp.exists() else 0 for lp in logs]
        if s != sizes:
            sizes, last = s, time.time()
        if len(phases) < len(marks) and s[0] > pos0:  # rank 0's milestones (read incrementally)
            with open(logs[0], "rb") as fh:
                fh.seek(max(0, pos0 - 256))
                chunk = fh.read().decode(errors="replace")
            pos0 = s[0]
            for k, m in marks.items():
                if k not in phases and m in chunk:
                    phases[k] = round(time.time() - t0, 1)
                    print(f"[{time.time() - T0:8.1f}s] rank 0: {k}", flush=True)
        limit = stall_s if "selftest_done" in phases else selftest_stall_s
        bad = [r for r, p in enumerate(procs) if p.poll() not in (None, 0)]
        if bad and failed_at is None:
            failed_at = time.time()
        if failed_at is not None and time.time() - failed_at > 120:
            stopped = f"rank(s) {bad} exited non-zero"
        elif time.time() - last > limit:
            stopped = f"stall: no rank printed for {limit:.0f} s"
        elif time.time() - t0 > timeout_s:
            stopped = f"timeout: {timeout_s:.0f} s"
        if stopped:
            for p in procs:
                if p.poll() is None:
                    p.kill()
            break
    rc = [p.wait() for p in procs]
    secs = round(time.time() - t0, 1)
    print(f"[{time.time() - T0:8.1f}s] done in {secs} s, rc {rc}{', STOPPED: ' + stopped if stopped else ''}",
          flush=True)
    if stopped or any(rc):
        for r in sorted(set([0] + [r for r, c in enumerate(rc) if c])):
            print(f"  rank {r} last lines:", *[f"\n    {ln}" for ln in _tail(logs[r])], flush=True)
    return {"rc": rc, "stopped": stopped, "seconds": secs, "phases": phases}


def _median(v):
    return round(statistics.median(v), 1) if v else None


def report(out: Path, run: dict, cpus: list[int]) -> dict:
    """The step table against plan 10's lines from the ranks' records -> the report (DIR/pd_prefill_probe.json)."""
    p = out / "pd_prefill_probe_ranks.json"
    rep = dict(run=run, launcher_cpus=f"{len(cpus)} CPUs, cap {sorted(CAP_CPUS)} excluded: "
               f"{not (set(cpus) & CAP_CPUS)}", job_cgroup=CG_STAT,
               lines=dict(go_ms=GO_MS, central_ms=CENTRAL_MS, kill_1m_ms=KILL_1M_MS, control_ms=CONTROL_MS,
                          control_tol=CONTROL_TOL, free_go_gib=FREE_GO_GIB, free_cap_gib=FREE_CAP_GIB))
    if not p.exists():
        rep["error"] = "no rank records (the probe stopped before the end)"
        (out / "pd_prefill_probe.json").write_text(json.dumps(rep, indent=1))
        print("VERDICT: incomplete (no rank records)", flush=True)
        return rep
    d = json.loads(p.read_text())
    r0 = d["ranks"][0]
    steps = d["steps_rank0"]
    rows, lines = {}, []
    for sh in d["warm_shapes"]:
        key = f"{sh[1]}x{sh[2]}"
        warm = [x for x in steps if x["phase"] == "warmup" and x["shape"] == key]
        reps = [x for x in steps if x["phase"].startswith("rep") and x["shape"] == key]
        loads = [x for x in warm[1:2] + reps]
        row = dict(pass0_s=round(warm[0]["wall_s"], 1) if warm else None, pass1_ms=r0["warm_ms"].get(f"prefill_{key}"),
                   reps_ms=r0["reps_ms"].get(key, []), median_ms=_median(r0["reps_ms"].get(key, [])),
                   outside_pct=[x["outside_pct"] for x in loads], cap_busy_pct=[x["cap_busy_pct"] for x in loads],
                   job_pct=[x["job_pct"] for x in loads])
        verdict = ""
        if key in GO_MS:
            m = row["median_ms"]
            verdict = (f"go <= {GO_MS[key]:.0f} (central {CENTRAL_MS[key]:.0f}, x{m / CENTRAL_MS[key]:.2f}): "
                       f"{'PASS' if m is not None and m <= GO_MS[key] else 'MISS'}") if m is not None else "no data"
            if key == "2048x1048576" and m is not None and m > KILL_1M_MS:
                verdict += f"; KILL (> {KILL_1M_MS:.0f})"
        elif key in CONTROL_MS:
            ref = CONTROL_MS[key]
            dev1 = None if row["pass1_ms"] is None else row["pass1_ms"] / ref - 1
            devm = None if row["median_ms"] is None else row["median_ms"] / ref - 1
            ok = dev1 is not None and abs(dev1) <= CONTROL_TOL
            verdict = (f"control j16 {ref:.0f}: pass 1 {dev1 * 100:+.1f}%, median {devm * 100:+.1f}% "
                       f"({'within' if ok else 'OUTSIDE'} +-{CONTROL_TOL * 100:.0f}% on pass 1)") if dev1 is not None \
                else "no data"
        row["verdict"] = verdict
        rows[key] = row
        lines.append(f"{key}: pass0 {row['pass0_s']} s, pass1 {row['pass1_ms']} ms, median of {len(row['reps_ms'])} "
                     f"{row['median_ms']} ms (reps {row['reps_ms']}); outside % {row['outside_pct']}, cap busy % "
                     f"{row['cap_busy_pct']}; {verdict}")
    free = [r["free_hbm_gib"] for r in d["ranks"]]
    fmin = min(f for f in free if f is not None) if any(f is not None for f in free) else None
    page_b = r0["page_bytes"]
    pages = None if fmin is None or not page_b else BASE_PAGES + int((fmin - MARGIN_GIB) * 2 ** 30 // page_b)
    rep.update(steps=rows, free_hbm_gib=free, free_hbm_min_gib=fmin, page_bytes=page_b, snap_bytes=r0["snap_bytes"],
               projected_pages=pages, weight_bytes=[r["weight_bytes"] for r in d["ranks"]],
               pool_bytes=[r["pool_bytes"] for r in d["ranks"]], seconds_rank0=r0["seconds"],
               selftest=[dict(name=x.get("name"), rel_err=x.get("rel_err"), ok=x.get("ok"), seconds=x.get("seconds"))
                         for x in d["selftest"]],
               determinism=d["determinism"], ecfg=d["ecfg"])
    lines.append(f"free HBM per rank (GiB): min {fmin}, max "
                 f"{max(f for f in free if f is not None) if fmin is not None else None}; "
                 f"go >= {FREE_GO_GIB}: {'PASS' if fmin is not None and fmin >= FREE_GO_GIB else 'MISS'}"
                 + (f"; < {FREE_CAP_GIB}: the arena gain is capped" if fmin is not None and fmin < FREE_CAP_GIB
                    else ""))
    lines.append(f"arena pages = {BASE_PAGES} + (min free {fmin} GiB - {MARGIN_GIB} GiB margin) / page {page_b} B "
                 f"(slots and snapshots resident in the probe) = {pages}")
    lines.append(f"weights per rank {min(rep['weight_bytes']) / 1e9:.3f}-{max(rep['weight_bytes']) / 1e9:.3f} GB, "
                 f"pools {min(rep['pool_bytes']) / 1e9:.3f}-{max(rep['pool_bytes']) / 1e9:.3f} GB; rank 0 seconds "
                 f"{r0['seconds']}")
    rep["table"] = lines
    (out / "pd_prefill_probe.json").write_text(json.dumps(rep, indent=1, default=str))
    for ln in lines:
        print("RESULT", ln, flush=True)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR") or ".")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--selftest-stall-s", type=float, default=3600.0)
    ap.add_argument("--stall-s", type=float, default=900.0)
    ap.add_argument("--timeout-s", type=float, default=4.5 * 3600)
    ap.add_argument("--comm-port", type=int, default=COMM_PORT)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--world", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        rank_worker(a)
        return
    from merlin.serving.glm5_flash.service import settings as S

    cpus = pin_off_cap()
    mtp = S.apply_profile_mtp(PROFILE)  # (GLM_MTP for the ranks: the profile's k, as the frontend sets it)
    os.environ.setdefault("GLM_SELFTEST_TIMEOUT_S", "1800")  # (probe only: cold self-test compiles at 2048 x 1M)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    world = S.topology(S.PROFILES[PROFILE])[0]  # (32; the CPU stub's own world under GLM_SERVICE_TEST_STUB=1)
    head = os.popen(f"git -C {ROOT} rev-parse HEAD 2>/dev/null").read().strip()
    print(f"[{time.time() - T0:8.1f}s] probe {PROFILE}: head {head} cores {os.environ.get('NEURON_RT_VISIBLE_CORES')} "
          f"MTP k {mtp} reps {a.reps}; launcher on {len(cpus)} CPUs (cap excluded: {not (set(cpus) & CAP_CPUS)}); "
          f"job cgroup {CG_STAT}", flush=True)
    run = spawn(world, ["--worker", "--out", str(out), "--reps", str(a.reps)], out, a.comm_port,
                a.selftest_stall_s, a.stall_s, a.timeout_s)
    run["head"] = head
    report(out, run, cpus)
    sys.exit(0 if not run["stopped"] and not any(run["rc"]) else 4)


if __name__ == "__main__":
    main()
