"""glm-agentx-uc-c32 plan 9 step 3: the fused CP decode site (level 2, the indexer scores in the select kernel) on the
P/D decode pool, on device: its verify-iteration ladder fused against unfused, after its startup self-test.

    python -m merlin.serving.glm5_flash.bench.pd_fuse_ladder --out DIR       (32 cores: NEURON_RT_VISIBLE_CORES)

One 32-rank replica of AGENTX_UC_C32_PD_D (the 8P:8D deployment's decode pool: TP8 x DP4 x EP32, MTP k = 3 verify rows
16 / 24 = 4 / 6 requests x 4, the profile's dsa_cp_fuse 2 on those rows). Every rank, in order:
  1. builds the engine (`worker.build_engine`) and runs the served startup self-test (`selftest.run_engine`: the D
     pool's verify-path cases, with the fused site's cases, one per fused (B, n, Pl) shape: 16 / 24 rows at every verify
     bucket from 262,144, fused against unfused with the real TP collectives); any failure exits the rank non-zero, and
     the launcher reports the frozen KILL;
  2. allocates the request pools;
  3. warms the ladder (SHAPES: 16 / 24 rows x 262k / 393k / 786k / 1M, plan 11's "warm" iteration form,
     `dpool.iter_plan`) in both arms: "u" (dsa.CP_FUSE 0: today's unfused decode pool) and "f2" (the profile's level 2;
     CP_FUSE_ROWS stays the profile's). The arm is the module level the traced regions read, which Dynamo guards: each
     arm keeps its own graphs. The run stops unless switching to f2 compiled new graphs (the DSA-bearing regions), and
     records any recompile after the warm-up. During each shape's pass 0 a CPU barrier follows every region launch
     (the probe's `SyncAfter`), so no rank waits inside a collective for a peer's compile;
  4. times rounds behind the quiet gate (plan 9 step 2's: the 10 s pre-window outside load, host /proc/stat busy minus
     this job's cgroup usage over the launcher's 1 s samples with every rank idle, <= 1.0 core; polls every 10 s, waits
     <= 10 min, after which the round runs and does not count): per round every shape, its arms in ABBA order (u, f2,
     f2, u); a visit = one fresh iteration, then a chain of ITERS pipelined iterations in the served order (launch the
     next from the in-flight one, the gloo exchange, read the in-flight one); its statistic = the chain's time per
     iteration (first launch to last read / (ITERS + 1); the read-to-read median beside it).
Statistic (rank 0): per shape, the median over counting rounds of the per-round improvement mean(u) - mean(f2) (ms per
verify iteration). Frozen lines (the lead's, before data): GO if the 1M step improves >= 8 ms at 16 rows and >= 10 ms
at 24 rows, every self-test having passed; KILL if a self-test fails or the 16-row 1M improvement is < 3 ms; else
PARTIAL; INVALID below 5 counting rounds. Rounds run until 8 count (at most 14, none past --time-end-s).

The launcher (`deep_premium_probe`'s): Neuron health before (exit 2 without running when neuron8-15 or this job's
chips report an unhealthy component) and after, the 1 s load sampler, the rank processes off the agents' CPU cap in
fresh temp working directories with the service's rank environment (GLM_PROFILE, GLM_MTP = the profile's k, one
NEURON_RT_ROOT_COMM_ID, NEURON_RT_EXEC_TIMEOUT from the job), and its watchdogs (a shape's pass 0 past --warm-stall-s,
no rank output for --stall-s while no neuronx-cc runs, --timeout-s, a failed rank). Writes DIR/result.json (rank 0).
With GLM_SERVICE_TEST_STUB=1 and --world 8: the CPU plumbing only (stub engine and self-test, no arms).

glm-agentx-uc-c32 plan 40 step 2 (`--ab f2f3`): the same ladder with arms "f2" (dsa.CP_FUSE 2: D1's served level-2
site) and "f3" (level 3, the profile's: the one-program site with its in-kernel TP all-gather), ABBA (f2, f3, f3, f2),
SHAPES 24 x 786,432 (the frozen shape) and 16 x 786,432 (information); the self-test is the served one (with the site's
level 3 vs 2 bitwise cases). Statistic: per shape the median over counting rounds of mean(f2) - mean(f3) ms per
verify iteration. Frozen lines (plan 40, before data): GO if the 24 x 786k iteration improves >= 8 ms with every
self-test passed; KILL if a self-test fails or it improves < 8 ms; INVALID below 5 counting rounds."""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from merlin.serving.glm5_flash.bench import deep_premium_probe as DP

MOD = "merlin.serving.glm5_flash.bench.pd_fuse_ladder"
ROOT = DP.ROOT
PROFILE = "AGENTX_UC_C32_PD_D"
ROWS = (16, 24)
BUCKETS = (262144, 393216, 786432, 1048576)
SHAPES = tuple((B, C) for B in ROWS for C in BUCKETS)
ARMS = {"u": 0, "f2": 2}
ABBA = ("u", "f2", "f2", "u")
BASE, NEW = "u", "f2"  # the arms the statistic compares (mean(BASE) - mean(NEW))
MODE = "uf2"
AB_MODES = {  # --ab: plan 9's ladder (u vs f2) or plan 40 step 2's (f2 vs f3)
    "uf2": dict(arms={"u": 0, "f2": 2}, abba=("u", "f2", "f2", "u"), shapes=SHAPES, base="u", new="f2"),
    "f2f3": dict(arms={"f2": 2, "f3": 3}, abba=("f2", "f3", "f3", "f2"), shapes=((24, 786432), (16, 786432)),
                 base="f2", new="f3"),
}
P40_GO_24 = 8.0  # plan 40 step 2's line: >= 8 ms saved per 24 x 786k verify iteration (f2 - f3); --go-ms sets it
ITERS = 20
GO_16, GO_24, KILL_16 = 8.0, 10.0, 3.0  # ms per verify iteration at 1M (the lead's frozen lines)
SALT = 1
T0 = time.time()


# ---------------------------------------------------------------------------------------------- pure (CPU-tested)


def configure(ab: str, go_ms: float | None = None) -> None:
    """Select the ladder's arms, ABBA order, shapes and compared pair (`AB_MODES`); go_ms: f2f3's GO line."""
    global ARMS, ABBA, SHAPES, BASE, NEW, MODE, P40_GO_24
    if go_ms is not None:
        P40_GO_24 = float(go_ms)
    m = AB_MODES[ab]
    ARMS, ABBA, SHAPES, BASE, NEW, MODE = dict(m["arms"]), tuple(m["abba"]), tuple(m["shapes"]), m["base"], m["new"], ab


def summarize(visits: list[dict], rounds: list[dict]) -> dict:
    """Per shape: the per-round improvement mean(u) - mean(f2) over counting rounds, its median (the statistic), the
    arms' medians; the frozen reading."""
    counting = sorted(r["round"] for r in rounds if r.get("counts"))
    per = {}
    for B, C in SHAPES:
        diffs, us, fs = [], [], []
        for r in counting:
            u = [v["chain_ms"] for v in visits if v["round"] == r and (v["B"], v["C"]) == (B, C) and v["arm"] == BASE]
            f = [v["chain_ms"] for v in visits if v["round"] == r and (v["B"], v["C"]) == (B, C) and v["arm"] == NEW]
            if u and f:
                diffs.append(sum(u) / len(u) - sum(f) / len(f))
                us += u
                fs += f
        per[f"{B}x{C}"] = dict(B=B, C=C, rounds=len(diffs), improve_ms=statistics.median(diffs) if diffs else None,
                               improve_min=min(diffs) if diffs else None, improve_max=max(diffs) if diffs else None,
                               **{f"{BASE}_ms": statistics.median(us) if us else None,
                                  f"{NEW}_ms": statistics.median(fs) if fs else None})
    s = dict(counting_rounds=len(counting), rounds=len(rounds), shapes=per)
    s["verdict"], s["conditions"] = verdict(s)
    return s


def verdict(s: dict, selftest_ok: bool = True) -> tuple[str, dict]:
    """The lead's frozen lines on the 1M improvements (16 and 24 rows); --ab f2f3: plan 40's on 24 x 786k."""
    if MODE == "f2f3":
        i24 = s["shapes"].get("24x786432", {}).get("improve_ms")
        c = dict(counting_rounds=s["counting_rounds"], improve_24_786k=i24, selftest_ok=selftest_ok)
        if not selftest_ok:
            return "KILL (a startup self-test failed)", c
        if s["counting_rounds"] < DP.MIN_ROUNDS or i24 is None:
            return "INVALID", c
        return ("GO", c) if i24 >= P40_GO_24 else (f"KILL (24 x 786k improvement {i24:.2f} ms < {P40_GO_24:g})", c)
    i16 = s["shapes"].get(f"16x{BUCKETS[-1]}", {}).get("improve_ms")
    i24 = s["shapes"].get(f"24x{BUCKETS[-1]}", {}).get("improve_ms")
    c = dict(counting_rounds=s["counting_rounds"], improve_16_1M=i16, improve_24_1M=i24, selftest_ok=selftest_ok)
    if not selftest_ok:
        return "KILL (a startup self-test failed)", c
    if s["counting_rounds"] < DP.MIN_ROUNDS or i16 is None or i24 is None:
        return "INVALID", c
    if i16 < KILL_16:
        return f"KILL (16-row 1M improvement {i16:.2f} ms < {KILL_16:g})", c
    if i16 >= GO_16 and i24 >= GO_24:
        return "GO", c
    return "PARTIAL", c


# ------------------------------------------------------------------------------------------------------- launcher


def spawn(a, out: Path, comm_port: int) -> dict:
    """`deep_premium_probe.spawn`'s launcher for this module's ranks -> {"rc", "stopped", "seconds"}."""
    port = DP._free_port()
    procs, logs = [], []
    cores = DP._cores(a.world)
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
        wd = tempfile.mkdtemp(prefix=f"ladder_r{r}_")
        lp = out / f"ladder_r{r:02d}.log"
        argv = [sys.executable, "-m", MOD, "--worker", "--out", str(out), "--rank", str(r), "--world", str(a.world),
                "--port", str(port), "--t0", str(a.t0), "--time-end-s", str(a.time_end_s), "--rounds", str(a.rounds),
                "--max-rounds", str(a.max_rounds), "--gate-line", str(a.gate_line), "--gate-max-wait-s",
                str(a.gate_max_wait_s), "--ab", a.ab, "--go-ms", str(a.go_ms)]
        with open(lp, "wb") as fh:
            procs.append(subprocess.Popen(argv, env=env, cwd=wd, stdin=subprocess.DEVNULL, stdout=fh,
                                          stderr=subprocess.STDOUT))
        logs.append(lp)
    DP.say0(f"{a.world} ranks on cores {cores[0]}-{cores[-1]} (gloo {port}, NEURON_RT_ROOT_COMM_ID 127.0.0.1:"
            f"{comm_port}, NEURON_RT_EXEC_TIMEOUT {os.environ.get('NEURON_RT_EXEC_TIMEOUT', '3600 (default)')})")
    t0 = last = time.time()
    sizes, stopped, failed_at, echo_at, warm = None, None, None, 0, None
    while any(p.poll() is None for p in procs):
        time.sleep(2)
        s = [lp.stat().st_size if lp.exists() else 0 for lp in logs]
        if s != sizes:
            sizes, last = s, time.time()
        lines, echo_at = DP.echo_lines(logs[0], echo_at)
        for ln in lines:
            print(f"[{time.time() - DP.T0:8.1f}s] r0 {ln}", flush=True)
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
            stopped = f"warm-up stall: {warm[0]} pass 0 past {a.warm_stall_s:.0f} s (neuronx-cc: {DP.compiling()})"
        elif time.time() - last > a.stall_s and not DP.compiling():
            stopped = f"stall: no rank printed for {a.stall_s:.0f} s and no neuronx-cc runs"
        elif time.time() - a.t0 > a.timeout_s:
            stopped = f"timeout: {a.timeout_s:.0f} s from the job start"
        if stopped:
            for p in procs:
                if p.poll() is None:
                    p.kill()
            break
    rc = [p.wait() for p in procs]
    for ln in DP.echo_lines(logs[0], echo_at)[0]:
        print(f"[{time.time() - DP.T0:8.1f}s] r0 {ln}", flush=True)
    secs = round(time.time() - t0, 1)
    DP.say0(f"ranks done in {secs} s, rc {rc}{', STOPPED: ' + stopped if stopped else ''}")
    st_fail = []
    for r, lp in enumerate(logs):
        st_fail += [f"r{r}: {ln.strip()[:240]}" for ln in DP._tail(lp, 4000) if "SELFTEST FAIL" in ln or "MISMATCH" in ln]
    if stopped or any(rc):
        for r in sorted(set([0] + [r for r, c in enumerate(rc) if c])):
            print(f"  rank {r} last lines:", *[f"\n    {ln}" for ln in DP._tail(logs[r])], flush=True)
    return {"rc": rc, "stopped": stopped, "seconds": secs, "selftest_fail": st_fail[:40]}


def launch(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cores = DP._cores(a.world)
    chips = sorted({c // 4 for c in cores})
    h0 = DP.read_health()
    DP.say0(f"head {os.popen(f'git -C {ROOT} rev-parse HEAD 2>/dev/null').read().strip()} cores "
            f"{os.environ.get('NEURON_RT_VISIBLE_CORES')} chips {chips}; health before: "
            + " ".join(f"neuron{d}=[{t}]" for d, t in h0.items()))
    stub = os.environ.get("GLM_SERVICE_TEST_STUB") == "1"
    bad = [] if stub else DP.health_bad(h0, set(DP.HEALTH_GATE) | set(chips))
    (out / "health_before.json").write_text(json.dumps({str(k): v for k, v in h0.items()}, indent=1))
    if bad:
        DP.say0(f"NOT RUNNING: unhealthy device(s) {bad} among neuron8-15 and this job's chips {chips}")
        return 2
    from merlin.serving.glm5_flash.service import settings as S

    mtp = S.apply_profile_mtp(PROFILE)  # the frontend's: GLM_MTP = the profile's k unless set; the ranks inherit it
    comm = a.comm_port or S.COMM_PORTS[0]
    DP.say0(f"job CPUs (off the cap): {len(DP.pin_off_cap())}; GLM_MTP {mtp}")
    smp = DP.Sampler(out / "hostload_1s.tsv")
    smp.start()
    try:
        run = spawn(a, out, comm)
    finally:
        smp.stop_ev.set()
    h1 = DP.read_health()
    (out / "health_after.json").write_text(json.dumps({str(k): v for k, v in h1.items()}, indent=1))
    changed = {d: (h0.get(d), t) for d, t in h1.items() if h0.get(d) != t}
    DP.say0("health after: " + " ".join(f"neuron{d}=[{t}]" for d, t in h1.items())
            + f"; changed: {changed if changed else 'none'}")
    res = out / "result.json"
    if run["selftest_fail"]:
        DP.say0(f"VERDICT KILL (a startup self-test failed): {run['selftest_fail'][:6]}")
        (out / "selftest_fail.json").write_text(json.dumps(run["selftest_fail"], indent=1))
    elif res.exists():
        s = json.loads(res.read_text()).get("summary") or {}
        DP.say0(f"RESULT counting rounds {s.get('counting_rounds')} of {s.get('rounds')}; VERDICT {s.get('verdict')}")
    else:
        DP.say0("RESULT none (rank 0 wrote no result.json)")
    return 4 if run["stopped"] or any(run["rc"]) else 0


# ---------------------------------------------------------------------------------------------------- rank side


def graphs() -> int:
    """Dynamo's compiled-graph count in this process."""
    from torch._dynamo.utils import counters

    return int(counters["stats"]["unique_graphs"])


def set_arm(arm: str) -> None:
    from merlin.serving.glm5_flash.neuron.ops import dsa

    dsa.CP_FUSE = ARMS[arm]  # (level 3's site kernel and its world are built by the engine at the profile's level 3)


def chain(eng, ecfg, B: int, C: int, xch) -> dict:
    """One fresh iteration, then ITERS pipelined ones in the served order (`dpool.timed_case`'s) -> the chain's time per
    iteration (first launch to last read / (ITERS + 1)), the read-to-read median, the first fresh iteration."""
    from merlin.serving.glm5_flash.bench import dpool as DPL

    t1 = time.perf_counter()
    eng.spec_read(eng.spec_launch(DPL.iter_plan(ecfg, B, C, "warm", salt=SALT)))
    fresh = (time.perf_counter() - t1) * 1e3
    plan = DPL.iter_plan(ecfg, B, C, "warm", salt=SALT + 7)
    gc.collect()
    gc.freeze()
    gc.disable()
    try:
        t1 = time.perf_counter()
        h = eng.spec_launch(plan)
        reads = []
        for _ in range(ITERS):
            h2 = eng.spec_launch(plan, h)
            xch(None)
            eng.spec_read(h)
            reads.append(time.perf_counter())
            h = h2
        eng.spec_read(h)
        reads.append(time.perf_counter())
    finally:
        gc.enable()
        gc.unfreeze()
    rr = [(reads[i] - reads[i - 1]) * 1e3 for i in range(1, len(reads))]
    return dict(chain_ms=round((reads[-1] - t1) * 1e3 / (ITERS + 1), 4), rr_med_ms=round(statistics.median(rr), 4),
                fresh_ms=round(fresh, 3))


def worker(a) -> None:
    import functools

    import torch
    import torch.distributed as dist

    log = DP._init(a)
    out = Path(a.out)
    rec = DP.Records(out, a.rank)
    from merlin.serving.glm5_flash.bench import dpool as DPL
    from merlin.serving.glm5_flash.service import selftest as ST
    from merlin.serving.glm5_flash.service import settings as S
    from merlin.serving.glm5_flash.service import worker as W

    def say(*x):
        log(DP.ECHO_TAG, *x)

    stub = S.stub_enabled()
    ecfg = S.engine_config(world=a.world) if stub else S.engine_config()
    assert S.profile().name == PROFILE and ecfg.world == a.world and ecfg.spec_n == 4, (S.profile().name, ecfg.world)
    assert all(B in ecfg.spec_rows and C in ecfg.spec_buckets for B, C in SHAPES), (ecfg.spec_rows, ecfg.spec_buckets)
    if not stub:  # the profile's level serves the ladder's highest arm (plan 40: level 3, so f2 / f3 both trace)
        assert ecfg.dsa_cp_fuse >= max(ARMS.values()) and tuple(ecfg.dsa_cp_fuse_rows) == ROWS, (
            ecfg.dsa_cp_fuse, ecfg.dsa_cp_fuse_rows, ARMS)
    rec("config", profile=PROFILE, ecfg=ecfg.to_dict() if hasattr(ecfg, "to_dict") else {}, stub=stub)
    t0 = time.time()
    eng = W.build_engine(ecfg, a.rank, a.world, log)
    if a.rank == 0:
        say(f"profile {PROFILE}: world {ecfg.world} tp {ecfg.tp} dp {ecfg.dp}, rows {ecfg.spec_rows}, buckets "
            f"{ecfg.spec_buckets[0]}..{ecfg.spec_buckets[-1]}, dsa_cp_fuse {ecfg.dsa_cp_fuse} rows "
            f"{ecfg.dsa_cp_fuse_rows}; engine in {time.time() - t0:.0f} s{' (STUB)' if stub else ''}")
    # 1. the served startup self-test (exits the rank non-zero on any failure)
    t0 = time.time()
    res = ST.run_engine(eng, a.rank, a.world, say if a.rank == 0 else log, stub=stub,
                        release=None if stub else W._release_quiet)
    rec("selftest", seconds=round(time.time() - t0, 1), cases=res)
    if a.rank == 0:
        fused = [c for c in res if "dsa_cp_decode_fuse" in str(c.get("name", c)) or "dsa_cp_site" in str(c.get("name", c))]
        say(f"SELFTEST passed: {len(res)} cases in {time.time() - t0:.0f} s, {len(fused)} fused-site cases")
    W._release(log, "self-test")
    # 2. the request pools
    if hasattr(eng, "alloc_pools"):
        eng.alloc_pools()
    W._release(log, "pools")
    # 3. warm-up: every shape in each arm (u first: today's graphs), pass 0 then pass 1
    xch = W.Exchange(a.rank)
    arms = tuple(ARMS) if not stub else (BASE,)
    g_before = {}
    for arm in arms:
        if not stub:
            set_arm(arm)
            g_before[arm] = graphs()
        for rep in (0, 1):
            for B, C in sorted(SHAPES, key=lambda s: (-s[1], -s[0])):
                if rep == 0 and not stub:
                    W._release_quiet()
                if rep == 0 and a.rank == 0:
                    say(f"WARM-BEGIN {arm} spec {B}x{C}")
                t1 = time.perf_counter()
                DP.sync_launches(eng, functools.partial(DP._barrier, dist, torch), rep == 0)
                try:
                    h = eng.spec_launch(DPL.iter_plan(ecfg, B, C, "warm", salt=rep))
                finally:
                    DP.sync_launches(eng, None, False)
                eng.spec_read(h)
                dt = (time.perf_counter() - t1) * 1e3
                rec("warm", arm=arm, B=B, C=C, rep=rep, ms=round(dt, 2))
                if a.rank == 0:
                    say(f"{'WARM-END ' if rep == 0 else 'warm '}{arm} spec {B}x{C} pass {rep}: {dt:.1f} ms")
        if not stub:
            new = graphs() - g_before[arm]
            rec("graphs", arm=arm, new=new)
            if a.rank == 0:
                say(f"arm {arm}: {new} graphs compiled in its warm-up")
            if arm == NEW and new <= 0:
                raise RuntimeError(f"switching dsa.CP_FUSE to {ARMS[NEW]} compiled no new graph: the arms would share "
                                   "graphs")
    g_timed = graphs() if not stub else 0
    W._release(log, "warm-up")
    # 4. the timed rounds
    hl1 = out / "hostload_1s.tsv"
    visits, rounds = [], []
    n_count, r = 0, 0
    if a.rank == 0:
        say(f"timed phase: rounds over {len(SHAPES)} shapes x arms {ABBA if not stub else (BASE,)} x (1 fresh + {ITERS}"
            f" pipelined iterations); gate: pre-window {DP.GATE_WIN_S:g} s outside <= {a.gate_line:g} core (wait <= "
            f"{a.gate_max_wait_s:g} s); until {a.rounds} count (max {a.max_rounds}, none past {a.time_end_s:.0f} s)")
    idle_from = time.time()
    while True:
        stop = DP._bcast(a, dist, n_count >= a.rounds or r >= a.max_rounds or time.time() - a.t0 > a.time_end_s)
        if stop:
            break
        g = DP.gate(a, hl1, dist, say, idle_from)
        tr0 = time.time()
        for B, C in SHAPES:
            for arm in (ABBA if not stub else (BASE,)):
                if not stub:
                    set_arm(arm)
                DP._barrier(dist, torch)
                v = chain(eng, ecfg, B, C, xch)
                v.update(round=r, B=B, C=C, arm=arm)
                rec("visit", **v)
                if a.rank == 0:
                    visits.append(v)
            if a.rank == 0:
                vs = [v for v in visits if v["round"] == r and (v["B"], v["C"]) == (B, C)]
                say(f"round {r} {B}x{C}: " + " ".join(f"{v['arm']} {v['chain_ms']:.2f}" for v in vs))
        tr1 = time.time()
        idle_from = time.time()
        rr = None
        if a.rank == 0:
            hz, rows = DP.read_hostload(hl1, tail_bytes=1 << 16)
            inwin = DP.window_load(rows, hz, tr0, tr1)
            rr = dict(round=r, counts=bool(g["quiet"]), gate_wait_s=g["waited_s"], pre=g["pre"], in_window=inwin,
                      recompiles=(graphs() - g_timed) if not stub else 0)
            rounds.append(rr)
            say(f"round {r}: {'COUNTS' if rr['counts'] else 'does NOT count'} (pre-window outside "
                f"{(g['pre'] or {}).get('outside_cores')} cores after {g['waited_s']:.0f} s; in-window outside "
                f"{(inwin or {}).get('outside_cores')}; recompiles {rr['recompiles']}); {tr1 - tr0:.0f} s")
            write_result(out, visits, rounds, final=False)
        rr = DP._bcast(a, dist, rr)
        rec("round", **rr)
        n_count += int(rr["counts"])
        r += 1
    if not stub:
        from merlin.serving.glm5_flash.neuron.ops import dsa

        dsa.CP_FUSE = ecfg.dsa_cp_fuse  # (the profile's level)
    if a.rank == 0:
        s = write_result(out, visits, rounds, final=True)
        for key, v in s["shapes"].items():
            say(f"RESULT {key}: improvement {_f(v['improve_ms'])} ms per iteration (rounds {v['rounds']}, range "
                f"{_f(v['improve_min'])}..{_f(v['improve_max'])}); {BASE} {_f(v[BASE + '_ms'])}, {NEW} "
                f"{_f(v[NEW + '_ms'])}")
        say(f"VERDICT {s['verdict']}: {json.dumps(s['conditions'])}")
    DP._barrier(dist, torch)
    rec("done")
    if a.rank == 0:
        say("done")


def _f(x) -> str:
    return "None" if x is None else f"{x:.3f}"


def write_result(out: Path, visits: list, rounds: list, final: bool) -> dict:
    s = summarize(visits, rounds)
    lines = dict(go_24_786k=P40_GO_24) if MODE == "f2f3" else dict(go_16=GO_16, go_24=GO_24, kill_16=KILL_16)
    res = dict(final=final, profile=PROFILE, mode=MODE, shapes=[list(x) for x in SHAPES], arms=ARMS, abba=ABBA,
               iters=ITERS, lines=lines, summary=s, rounds=rounds, visits=visits)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR") or ".")
    ap.add_argument("--world", type=int, default=32)
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--rounds", type=int, default=DP.TARGET_ROUNDS)
    ap.add_argument("--max-rounds", type=int, default=DP.MAX_ROUNDS)
    ap.add_argument("--time-end-s", type=float, default=7800.0, help="no round starts past this (s from --t0)")
    ap.add_argument("--timeout-s", type=float, default=8700.0)
    ap.add_argument("--warm-stall-s", type=float, default=2400.0, help="a shape's warm-up pass 0 bound (cold compiles)")
    ap.add_argument("--stall-s", type=float, default=900.0)
    ap.add_argument("--comm-port", type=int, default=None)
    ap.add_argument("--gate-line", type=float, default=DP.GATE_LINE)
    ap.add_argument("--gate-max-wait-s", type=float, default=DP.GATE_MAX_WAIT_S)
    ap.add_argument("--ab", choices=sorted(AB_MODES), default="uf2",
                    help="arms: uf2 = plan 9's (u vs f2), f2f3 = plan 40 step 2's (f2 vs f3)")
    ap.add_argument("--go-ms", type=float, default=P40_GO_24,
                    help="--ab f2f3: GO when the 24 x 786k iteration improves by at least this (ms), else KILL")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.t0 = a.t0 or T0
    configure(a.ab, a.go_ms)
    if a.worker:
        worker(a)
        return 0
    return launch(a)


if __name__ == "__main__":
    sys.exit(main())
