"""glm-agentx-uc-c32 plan 9 step 1: one-core device microbenchmark of the CP-8 DSA decode site (`dsa.cp_decode`) at
AGENTX_UC_C32's verify block, the site unfused (today's C32 path) against the site with the multi-request in-kernel
indexer scores (`dsa_cp_fuse` 2, `cp_local_select_qk_tkg` i21.2), and the C1 solo block with this tree's kernel against
the parent's (i21.1). Device only (Trainium2, one LNC2 core).

    python -m merlin.serving.glm5_flash.bench.cp_fuse_b16 --out DIR [--base-kernel FILE] [--cases b16:1048576,...]

Every case runs the whole site as one compiled region per arm (one NEFF launch per call); the TP collectives are
replaced in every arm by the same local stand-ins (all-gather = cp copies concatenated, reduce-scatter = this rank's
slice; dsa.md's C1 table did the same), on the startup self-test's inputs (`selftest.cp_decode_fuse_case_inputs`:
rank 3, the deep rows; B 16: 4 requests at distinct bases) and random weights of the real shapes (Hl 8, cp 8):

  b16:C  B 16 = 4 requests x 4 rows, n 4: "u" fuse 0 (the unfused site) vs "f2" fuse 2 (at Pl < 8192 the in-kernel
         scores are gated off and fuse 2 runs level 1); --level1 C adds "f1" (fuse 1) to b16:C.
  c1:C   B 4 = one request, n 4, fuse 2: "new" (this tree's kernel) vs "old" (--base-kernel: the parent's
         dsa_cp_select_nki.py, loaded as a sibling module; the site traced with it, every other piece the same).

glm-agentx-uc-c32 plan 27 step 1 (the per-call fixed cost of the 64-head CP attention; one LNC2 core, integration C's
code: fuse 2 with the P/D decode pool's rows, `dsa.set_cp_fuse(2, rows=((16, 4), (24, 4)))`):

    python -m merlin.serving.glm5_flash.bench.cp_fuse_b16 --out DIR --cases attn:786432,site24:786432,site24:131072

  attn:C    on the B 24 block's own inputs (6 requests x 4 rows at distinct bases, `cp_decode_fuse_case_inputs` B 24)
            the attention-only regions of `dsa.decode_attn_lse_cp` (64 heads: q_lat all-gathered by the stand-in; sel /
            keepf from the real local select + merge kernels at level 2, `_pre_attn`, computed once on device):
            "a6x4" today's 24-row form (6 calls at B 4), "a12x2" 12 calls at B 2 (one row per program), "a4x4" /
            "a8x2" the 16-row forms on the first 16 rows, "a1x4" one call (the first 4 rows). Checks: a4x4 / a1x4
            bitwise a6x4's rows, a6x4 deterministic, finite, a6x4 within TOL of the CPU fp32 contract
            (`decode_lse_cp_reference`); a12x2 vs a6x4 recorded (bitwise or not).
  site24:C  the whole `dsa.cp_decode` site at B 24 n 4 on the same inputs at the gate's level (131,072: level 0;
            786,432: level 2): "site" against "site_noattn", the same site traced with every attention call replaced by
            zero outputs of its shapes, computed from q_lat (`_zero_cp` / `_zero_lse` through dsa's test hooks, set
            only around that arm's calls; its torch argument chain is dead then). Checks: site deterministic and finite.
  Readings (plan 27, frozen): S24 = (5/6) (T(a12x2) - T(a6x4)), S16 = (3/4) (T(a8x2) - T(a4x4)), A24 = T(a6x4),
  attention share = T(site) - T(site_noattn); T = the pipelined per-call time, the differences paired per round,
  medians over counting rounds. GO if S24 >= 0.40 ms and A24 >= 0.45 ms; KILL if S24 < 0.25 ms or A24 < 0.30 ms;
  between: the lead's call; INVALID below --min-rounds counting rounds of attn.
  Gate (the campaign's pre-window rule, every case): before each round a 10 s window with this process idle; the
  round counts when its outside load is <= --line cores; else it re-polls every 10 s up to --gate-max-wait-s and then
  runs the round anyway, not counting. The in-window load is recorded beside it (information).

glm-agentx-uc-c32 plan 29 step 1 (the confound-free split of the multi-request level-2 site's select path; one LNC2
core, C-prime's code: fuse 2 with the P/D decode pool's rows, as plan 27's cases):

    python -m merlin.serving.glm5_flash.bench.cp_fuse_b16 --out DIR --not-before HH:MM \
        --cases split24:786432,split16:786432,gp24:1048576,gp24:524288,kern:786432,gk24:786432

  Every site arm is a bench-local mirror of `cp_decode`'s level-2 multi-request path (`_site_mirror`: its op sequence
  at that level, n 4, on `cp_decode_fuse_case_inputs`' B-row block, the local collective stand-ins) and returns the same
  tuple (o, sel, keepf), so the page gather, the select calls, the candidate all-gather and the merge calls stay live in
  every arm (j70's site_noattn confound: its zeros depended only on q_lat, so all of them were dead code there). A stage
  is removed only by feeding its output as a region INPUT holding the identical value (taken from a collect run of the
  same mirror), so every later op does the same work:
  split24:C  B 24 (6 requests x 4 rows; select / merge in 16 + 8-row calls): "K" the served path; "P" pkc given (the
             torch page gather `arena_pk_ctx` removed); "S" P + (sel, cand) given (the select calls removed); "M" S +
             keepf given (the candidate all-gather, the merge calls and their slices removed); "A" M + the attention
             calls' (o_part, st) given (left: the lse combine, its all-gather, the reduce-scatter, w_uv; q_lat and its
             all-gather feed only the attention, so they leave with it); "N" K with every attention call replaced
             through dsa's test hook by zero outputs computed from (q_lat, sel, keepf) (the lead's fix of j70's arm).
  split16:C  B 16 (one 16-row select / merge call): "K", "P", "S", "M", "A" as above and "Ks" = K with the select and
             merge calls forced into two 8-row chunks (a mirror argument: a torch-graph change; no NKI source or
             constant is touched, so no cache-key hazard).
  gp24:C     B 24 at another bucket: "K", "P" (the gather's depth slope, the site's depth growth).
  kern:C     kernel-only regions on device-precomputed inputs of the B 24 block: "gath24" (`arena_pk_ctx` alone, 6
             requests), "sel16" (`cp_local_select_qk_tkg`, its first 16 rows: 4 requests) and "cand16"
             (`cp_local_select_cand_tkg` on sel16's own scores, from one debug=1 call): the scores' share; "null" (a
             region with one trivial op: the per-launch floor every kernel-only region carries; information).
  gk24:C     compiled, checked and timed LAST (the only new device code, `bench/cp_site_gather_nki.py`, so a fault in
             it cannot cost the split; result.json is written after every step): "gk24" the vector-offset SWDGE gather
             of the 24-row site's pk blocks straight from the arena (18 gathers of [128 x 8 KiB] per program, two
             buffers, a checksum output) against "gath24" and "null".
  Checks (before any timing; a failure prints both sides and the run exits 3): the served site (`dsa.cp_decode`) and
  K's o bitwise (the mirror), the collect run bitwise K, every arm's (o, sel, keepf) bitwise K's (N: sel / keepf
  bitwise, o finite and different), Ks bitwise K, K deterministic; gp24 K bitwise the served site and P bitwise K;
  kern: gath24 bitwise the CPU gather, sel16's debug scores within 1e-6 rel of `cp_local_select_qk_ref` and its sel /
  pick / candidates exact on them, sel16 bitwise its debug call, cand16's (sel, cand) bitwise sel16's; gk24: its
  debug=1 bytes bitwise gath24's pkc, its checksum exact, deterministic; null = base_r + 1.
  Readings (plan 29, frozen; T = the pipelined per-call time, differences paired per round, medians over counting
  rounds): split at 24 x 786k: gather = K - P, select = P - S, agmerge = S - M, attention = M - A, rest = A,
  attention' = K - N; the same split at 16 x 786k; GATH = K - P (24 x 786k); PAIR = Ks - K (16 x 786k); CONS = PAIR -
  0.05 ms; R24 = GATH + CONS; HIDE = T(gk24) / (P - S) (24 x 786k); information: the scores' share T(sel16) -
  T(cand16), GATH at 524k / 786k / 1M, the depth growth K(1M) - K(524k), the null floor and HIDE net of it ((gk24 -
  null) / (P - S)), the plan's conversion to ms per iteration (x 14 sites x 0.9: a 24-row iteration saves R24 per
  site, a 16-row one GATH16 = K - P at 16 x 786k). Lines (the lead's 12-21T21:28Z freeze): GO
  if R24 >= 0.25 ms per site, KILL if R24 < 0.12 ms, else the lead's call; HIDE and the plan's original HIDE clauses
  are reported as information. INVALID if K at 24 x 786k is outside 1.55-1.90 ms (j70: 1.729), if the mirror is not
  bitwise `dsa.cp_decode`, or if split24 / split16 have fewer than --min-rounds counting rounds; a bitwise difference
  of Ks vs K or of gk24's bytes vs gath24's (the step-2 premises) is a KILL.
  Gate (the job-4 pre-window idle gate): a 1 s sampler thread (DIR/hostload_1s.tsv; the process and its threads stay
  off the agents' CPU cap 25-28, 121-124) logs the host's /proc/stat busy (user + nice + system + steal), the job
  cgroup's cpu.stat usage, the cap's busy and the context switches every whole second; before each round, with the
  job idle, the outside load (host - job) over the sampler's seconds from 1 s after the job went idle, the last 10 s at
  most, must be <= --line cores (re-polled every 10 s up to --gate-max-wait-s; past it the round runs and does not
  count). The in-window readings (the sampler's covering seconds of each arm's window, and the snapshot) are
  information. Phase 2 starts no earlier than --not-before (the lead's quiet window).

glm-agentx-uc-c32 plan 40 step 1 (one NKI program per D-pool CP decode site, `neuron/ops/dsa_cp_site_nki.py`; one
LNC2 core, D1's code: fuse 2 with the decode pool's rows, as plan 29's cases):

    python -m merlin.serving.glm5_flash.bench.cp_fuse_b16 --out DIR --gate-max-wait-s 1800 --min-rounds 2 \
        --cases p40b24:786432,p40b24:131072,p40b16:786432,p40b16:131072

  p40b24:C / p40b16:C  B 24 (6 requests x 4 rows) / B 16 (4) at bucket C: "K" j91's level-2 mirror (the current site:
             page gather, the select calls per <= 16-row chunk, the candidate all-gather stand-in, the merge calls, the
             4-row attention calls, the lse combine), "SITE" the same site with everything from the page gather to the
             attention as ONE NKI program (`cp_site_tkg`: in-kernel pk gather, select, compaction, candidates, the
             all-gather's stand-in (this rank's candidates in every rank slot of a private HBM buffer, j91's
             torch.cat([cand] * cp)), merge, the 64-head attention of every row pair, request groups pipelined); the q
             path and the tail are the mirror's ops (`_epilogue40`). --p40-serial 1 adds "SITEs" (the same program,
             lanes emitted one after the other) at 24 x 786k. Where the gate runs level 0 (C 131,072: Pl 4096 < 8192)
             the served site ("L0", `dsa.cp_decode`) is timed beside them (information: what step 2 would replace at
             16-row 131k iterations).
  Checks (phase 1, before any timing): SITE's (o, sel, keepf) bitwise K's; SITE and K repeat bit for bit (two more
  calls each); where the gate runs level 2 (786k), SITE's o and K's bitwise the served site's (`dsa.cp_decode`); at
  level 0 (131k) the served site's o against K's is information (the lead's 17:50Z clarification: SITE24 bitwise the
  served site at 24 x 786k, bitwise j91's level-2 mirror K at 24 x 131k).
  Frozen lines (the lead's 12-22T17:05Z freeze): BITWISE FIRST: any difference at 24 x 786k or 24 x 131k is a KILL
  before timing (no case is timed); VALIDITY: K at 24 x 786k inside 1.55-1.95 ms and >= 2 valid rounds (else the
  timing lines are not evaluated); GO: SITE24 <= 1.00 ms at 24 x 786k; KILL: >= 1.30 ms; between: the lead's call.
  T = j91's statistic (per arm the median over counting rounds of the pipelined per-call time, rounds ABBA behind the
  job-4 pre-window idle gate); savings: the median of the rounds' paired K - SITE, per site and x 14 sites per verify
  iteration (16-row: at 786k against K, at 131k against the served level-0 site). The main case takes --rounds
  counting rounds, the others --info-rounds.

Phase 1, every case before any timing: compile each arm and check it (a failure is printed with both sides; the
run goes on and exits 3):
  b16  o of f2 (and f1) within TOL rel of u and finite, f2 deterministic; at the --qk-debug buckets the standalone
       kernel (debug) on device: its scores within 1e-6 rel per row of `cp_local_select_qk_ref` (CPU fp32), its sel /
       pick / candidates bitwise `cp_local_select_ref` run on its own scores (the selection exact on its scores);
  c1   the site's o new vs old bitwise.
Phase 2, the timing: `runtime.bench` (pipelined per call with 4 in flight: the device time per region plus the launch
gap; the synced median beside it), rounds per case with its arms in order, reversed on odd rounds (ABBA). Outside load
= the host's /proc/stat busy (user + nice + system + steal) minus this container's cgroup CPU usage, in cores
(recorded beside it: the cap CPUs' busy %, 25-28 and 121-124, the host's context switches per second, this process's
involuntary switches; the process runs off the cap CPUs). Before each round the pre-window gate (the campaign's 12-20
ruling): 10 s windows with this process idle until one shows outside <= --line cores, at most --gate-max-wait-s (past
it the round runs and does not count); the round counts when its pre-window was quiet; the in-window load is
information. A case takes rounds until --rounds count or --max-rounds ran. Per arm: the median over counting rounds;
per pair (b16: u - f2; c1: old - new; attn: a12x2 - a6x4, a8x2 - a4x4; site24: site - site_noattn) the median over
counting rounds of the paired differences; INVALID below --min-rounds counting rounds. Writes DIR/result.json after
every step; exit 0, or 3 when a check failed, 2 on a setup error.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import os
import resource
import statistics
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

CAP = (25, 26, 27, 28, 121, 122, 123, 124)  # the agents' CPU-work cap: this process stays off it
CP, HL, RANK, SEED, N = 8, 8, 3, 35000, 4
TOL = 2e-2  # selftest.TOL
SC_REL = 1e-6  # the in-kernel scores vs the fp32 CPU reference (test_dsa_cp_fuse)
T0 = time.time()
STATE = {"last": time.time(), "where": "start"}
LAST = {"t": None, "out": None}  # the last outside-load measurement: (monotonic time, cores)
PKG = "merlin.serving.glm5_flash.neuron.ops"


def log(msg: str) -> None:
    STATE.update(last=time.time(), where=msg)
    line = f"[{time.time() - T0:8.1f}s] {msg}"
    print(line, flush=True)
    if LOGF[0] is not None:
        LOGF[0].write(line + "\n")
        LOGF[0].flush()


LOGF = [None]
SAVE = [None]  # main's result.json writer (plan 29: time_case saves after every round)


def parse_not_before(v: str | None, now: float | None = None) -> float:
    """--not-before: '' (none: 0.0), epoch seconds, or HH:MM[:SS] UTC -> epoch seconds (today's; a time more than 6 h
    before now is tomorrow's)."""
    if not v:
        return 0.0
    try:
        return float(v)
    except ValueError:
        pass
    h, m, *sec = (int(x) for x in v.split(":"))
    now = time.time() if now is None else now
    t = now - now % 86400 + h * 3600 + m * 60 + (sec[0] if sec else 0)
    if t < now - 6 * 3600:  # e.g. 00:10 given at 23:50: tomorrow's
        t += 86400
    return t


def _watchdog(stall_s: float) -> None:
    while True:
        time.sleep(10)
        if time.time() - STATE["last"] > stall_s:
            print(f"STALL: no progress for {stall_s:.0f} s after: {STATE['where']}", flush=True)
            os._exit(4)


# ------------------------------------------------------------------------------------------------- host load


HZ = os.sysconf("SC_CLK_TCK")


def _cg_stat() -> str | None:
    try:
        for line in open("/proc/self/cgroup"):
            idx, _, path = line.strip().split(":", 2)
            if idx == "0":
                p = "/sys/fs/cgroup" + path.rstrip("/") + "/cpu.stat"
                return p if os.path.exists(p) else ("/sys/fs/cgroup/cpu.stat" if os.path.exists(
                    "/sys/fs/cgroup/cpu.stat") else None)
    except OSError:
        pass
    return None


CG = _cg_stat()


def _cg_usage_us() -> int | None:
    if CG:
        for line in open(CG):
            if line.startswith("usage_usec"):
                return int(line.split()[1])
    for q in ("/sys/fs/cgroup/cpuacct/cpuacct.usage", "/sys/fs/cgroup/cpu,cpuacct/cpuacct.usage"):
        if os.path.exists(q):
            return int(open(q).read()) // 1000
    return None


def snap() -> dict:
    busy = tot = cb = ct = ncpu = ctxt = 0
    for line in open("/proc/stat"):
        if line.startswith("cpu") and line[3] != " ":
            f = line.split()
            v = [int(x) for x in f[1:9]]  # user nice system idle iowait irq softirq steal
            b = v[0] + v[1] + v[2] + v[7]
            busy, tot, ncpu = busy + b, tot + sum(v), ncpu + 1
            if int(f[0][3:]) in CAP:
                cb, ct = cb + b, ct + sum(v)
        elif line.startswith("ctxt"):
            ctxt = int(line.split()[1])
    return dict(t=time.monotonic(), busy=busy, tot=tot, ncpu=ncpu, cb=cb, ct=ct, ctxt=ctxt, cg=_cg_usage_us(),
                niv=resource.getrusage(resource.RUSAGE_SELF).ru_nivcsw)


def load(a: dict, b: dict) -> dict:
    """The load between two snaps; outside_cores: host busy minus this container's usage, in cores."""
    dt = max(1e-6, b["t"] - a["t"])
    span = dt * 1e6  # us
    host = (b["busy"] - a["busy"]) * 1e6 / HZ
    own = None if a["cg"] is None or b["cg"] is None else b["cg"] - a["cg"]
    out = None if own is None else max(0.0, (host - own) / span)
    LAST.update(t=b["t"], out=out)
    return dict(dt_s=round(dt, 3), host_busy_cores=round(host / span, 3),
                own_cores=None if own is None else round(own / span, 3),
                outside_cores=None if out is None else round(out, 3),
                cap_busy_pct=round(100 * (b["cb"] - a["cb"]) / max(1, b["ct"] - a["ct"]), 1),
                cs_per_s=round((b["ctxt"] - a["ctxt"]) / dt), own_nivcsw=b["niv"] - a["niv"])


def quiet(ld: dict, line: float) -> bool:
    return ld["outside_cores"] is not None and ld["outside_cores"] <= line


GATE_WIN_S = 10.0  # plan 29: the pre-window = the 1 s sampler's seconds with the job idle, the last 10 s at most ...
GATE_SETTLE_S = 1.0  # ... from this long after the job went idle ...
GATE_IDLE_MIN_S = 3.0  # ... and spanning at least this long (bench/dpool.py's job-4 gate: GATE_SETTLE_S, GATE_IDLE_S)


class Sampler1s(threading.Thread):
    """Plan 29 (the job-4 gate's 1 s sampler): every whole second one row (wall time, the host's /proc/stat busy ticks
    (user + nice + system + steal), the job cgroup's usage_usec (-1 if unknown), the cap CPUs' busy ticks, the context
    switches) in memory and to `path`. Started after the process left the cap CPUs, so it runs off them too."""

    def __init__(self, path: Path):
        super().__init__(daemon=True)
        self.path, self.rows, self.lock = path, [], threading.Lock()

    def run(self) -> None:
        with open(self.path, "w") as fh:
            fh.write(f"# hz={HZ} t_wall host_busy_ticks job_usage_usec cap_busy_ticks ctxt\n")
            nxt = int(time.time()) + 1
            while True:
                time.sleep(max(0.0, nxt - time.time()))
                s = snap()
                row = (time.time(), s["busy"], -1 if s["cg"] is None else s["cg"], s["cb"], s["ctxt"])
                with self.lock:
                    self.rows.append(row)
                fh.write(f"{row[0]:.3f} {row[1]} {row[2]} {row[3]} {row[4]}\n")
                fh.flush()
                nxt += 1
                if nxt <= time.time():  # a late wake-up (a loaded host): back on the next whole second
                    nxt = int(time.time()) + 1

    def between(self, t0: float, t1: float) -> list:
        with self.lock:
            return [r for r in self.rows if t0 <= r[0] <= t1]

    def covering(self, t0: float, t1: float) -> list:
        """The rows from the last one at or before t0 to the first one at or after t1 (the window's covering seconds;
        [] while the closing row does not exist yet)."""
        with self.lock:
            a = max((i for i, r in enumerate(self.rows) if r[0] <= t0), default=None)
            b = min((i for i, r in enumerate(self.rows) if r[0] >= t1), default=None)
            return [] if a is None or b is None else self.rows[a:b + 1]


SAMPLER = [None]


def rows_load(rows: list) -> dict | None:
    """The load over the sampler rows' span, in cores: host busy, job (cgroup), outside = host - job (None when the job's
    usage is unknown), the cap CPUs' busy %, the context switches per second, and whether no second is missing."""
    if len(rows) < 2 or rows[-1][0] <= rows[0][0]:
        return None
    a, b = rows[0], rows[-1]
    dt = b[0] - a[0]
    host = (b[1] - a[1]) / HZ / dt
    job = (b[2] - a[2]) / 1e6 / dt if a[2] >= 0 and b[2] >= 0 else None
    return dict(span_s=round(dt, 2), samples=len(rows), host_cores=round(host, 3),
                job_cores=None if job is None else round(job, 3),
                outside_cores=None if job is None else round(max(0.0, host - job), 3),
                cap_busy_pct=round(100 * (b[3] - a[3]) / HZ / dt / len(CAP), 1), cs_per_s=round((b[4] - a[4]) / dt),
                complete=all(y[0] - x[0] <= 1.5 for x, y in zip(rows, rows[1:])))


def gate_round(a, budget_s: float | None = None) -> dict:
    """The job-4 pre-window idle gate (plan 29; the campaign's 12-20 ruling, as bench/dpool.py): the job is idle from
    the call on (the previous round's calls were waited on); every 10 s the outside load over the 1 s sampler's seconds
    from GATE_SETTLE_S after the job went idle, the last GATE_WIN_S at most, is read; the round counts when it is <=
    a.line cores, and after a.gate_max_wait_s it runs anyway and does not count; past budget_s seconds from the start
    the gate gives up ("expired": the caller runs no further round)."""
    t_idle = time.time()
    t0 = time.monotonic()
    polls = []
    while True:
        time.sleep(GATE_WIN_S)
        now = time.time()
        if budget_s is not None and now - T0 > budget_s:
            return dict(quiet=False, expired=True, waited_s=round(time.monotonic() - t0, 1),
                        pre={"outside_cores": None}, polls=polls[-60:])
        rows = SAMPLER[0].between(max(t_idle + GATE_SETTLE_S, now - GATE_WIN_S), now) if SAMPLER[0] else []
        g = rows_load(rows) if rows and rows[-1][0] - rows[0][0] >= GATE_IDLE_MIN_S - 0.05 else None
        out = None if g is None else g["outside_cores"]
        polls.append(out)
        ok = out is not None and out <= a.line
        if ok or time.monotonic() - t0 >= a.gate_max_wait_s:
            return dict(quiet=ok, waited_s=round(time.monotonic() - t0, 1), pre=g or {"outside_cores": None},
                        polls=polls[-60:])
        if len(polls) % 6 == 0:
            log(f"quiet gate: pre-window outside {out} cores > {a.line} (cap {None if g is None else g['cap_busy_pct']}"
                f"%) for {time.monotonic() - t0:.0f} s; waiting (at most {a.gate_max_wait_s:.0f} s)")


# ------------------------------------------------------------------------------------------------- the site


def _ag_local(x, cp):
    """The all-gather stand-in: cp copies concatenated along dim 0 (rank order)."""
    return torch.cat([x] * cp, 0)


def _rs_local(x, cp, rank):
    """The reduce-scatter stand-in: this rank's slice along dim 0."""
    return x.reshape(cp, x.shape[0] // cp, *x.shape[1:])[rank]


def _site_old(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs, fuse):
    """`selftest._cp_decode_fuse_region` under its own code object: the "old" arm is traced with the parent's kernel in
    `dsa._CP_FUSE_KERNELS` and must not share a compiled-graph cache entry with the "new" arm."""
    return dsa.cp_decode(q, q, q_idx, wts, w, lat, pk, base_r, start, C, N, ag, rs, cp, fuse=fuse)[0]


def _qk_region(q_idx, wts, pkc, base_r, start, cp):
    return dsa._cp_select_call(2, q_idx, wts, pkc, base_r, start, cp=cp, debug=1)


def _attn_rows(qa, latv, sel, keepf, base_r, start, cp, rows, calls):
    """Plan 27: `calls` 64-head CP attention calls (`dsa.decode_attn_lse_cp`) of `rows` rows each over the first
    rows x calls rows, as `cp_decode`'s level-1 / 2 attention loop makes them (rows 4: CP_DECODE_ROWS) -> (o_lat
    [rows x calls, 64, 512] bf16, stats [2, rows x calls, 64] fp32)."""
    outs, sts = [], []
    for c in range(calls):
        i, j = c * rows, (c + 1) * rows
        o, st = dsa.decode_attn_lse_cp(qa[i:j], latv, sel[i:j], keepf[i:j], base_r[i:j], start[i:j], cp)
        outs.append(o)
        sts.append(st.view(2, rows, -1))
    return torch.cat(outs), torch.cat(sts, 1)


def _pre_attn(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag):
    """Plan 27: `cp_decode`'s level-2 site up to its attention (the in-kernel scores per select row chunk, the merge on
    the all-gathered candidates, q_lat all-gathered) -> (qa [B, cp Hl, 512] bf16, sel [B, 512] int32, keepf [B, 512]
    fp32): the attention regions' inputs."""
    B, Hl, _ = q.shape
    base, rank = dsa.cp_split_base(base_r, cp)
    Pl = dsa.cp_local_pages(C, cp) * dsa.PK_PAGE
    pbase_tok = torch.div(base, dsa.stripe(cp), rounding_mode="floor") * dsa.ARENA_PAGE
    pkc = dsa.arena_pk_ctx(pk, pbase_tok.view(B // N, N)[:, 0], Pl)
    qb = q_idx.to(torch.bfloat16)
    chunks = dsa.cp_select_row_chunks(B)
    outs = [dsa._cp_select_call(2, *dsa._row_chunk((qb, wts), i, j, B), pkc if (i, j) == (0, B) else
                                pkc[i // N:j // N], *dsa._row_chunk((base_r, start), i, j, B), cp=cp, debug=0)
            for i, j in chunks]
    sel, cand = dsa._cat_rows([o[0] for o in outs]), dsa._cat_rows([o[1] for o in outs])
    g = ag(cand).view(cp, B, 2, dsa.TOPK_POOLS)
    keepf = dsa._cat_rows([dsa._cp_select_call(1, g.reshape(-1) if (i, j) == (0, B) else g[:, i:j].reshape(-1),
                                               *dsa._row_chunk((base_r,), i, j, B), cp=cp, debug=0)
                           for i, j in chunks])
    q_lat = torch.einsum("bhd,hdr->bhr", q, w["w_uk"]) * dsa.SCALE
    qa = ag(q_lat.contiguous()).view(cp, B, Hl, dsa.KV_LORA).permute(1, 0, 2, 3).reshape(B, cp * Hl, dsa.KV_LORA)
    return qa, sel, keepf


def _site(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs):
    """Plan 27: the served site, `dsa.cp_decode` at the gate's level (fuse None: CP_FUSE with CP_FUSE_ROWS)."""
    return dsa.cp_decode(q, q, q_idx, wts, w, lat, pk, base_r, start, C, N, ag, rs, cp)[0]


def _site_noattn(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs):
    """Plan 27: `_site` under its own code object (its own compiled graphs), traced and called with the attention
    replaced by `_zero_cp` / `_zero_lse` (`attn_state`)."""
    return dsa.cp_decode(q, q, q_idx, wts, w, lat, pk, base_r, start, C, N, ag, rs, cp)[0]


def _zero_out(q_lat):
    """An attention call's outputs with its shapes, from q_lat (not a constant the compiler could fold through the
    combine): o_lat 0 [B, H, 512] bf16, stats [2, B H] fp32 = (-max 0, sum 1)."""
    B, H = q_lat.shape[0], q_lat.shape[1]
    z = q_lat[..., :1].float().reshape(1, B * H) * 0.0
    return q_lat * 0.0, torch.cat([z, z + 1.0], 0)


def _zero_cp(q_lat, lat_rows, sel, keep, base_r, start, cp):
    return _zero_out(q_lat)


def _zero_lse(q_lat, lat_rows, idxT, orow, bias):
    return _zero_out(q_lat)


ATTN0 = {}  # dsa's attention hooks at startup (None on device; the CPU contracts in a CPU dry run)


def attn_state(state: str) -> None:
    """Plan 27: dsa's attention hooks for an arm: "noattn" the zero outputs, "noattn_n" (plan 29's arm N) the zero
    outputs computed from (q_lat, sel, keep), else the startup's."""
    if state == "noattn":
        dsa._DECODE_LSE_CP_OVERRIDE, dsa._DECODE_LSE_OVERRIDE = _zero_cp, _zero_lse
    elif state == "noattn_n":
        dsa._DECODE_LSE_CP_OVERRIDE, dsa._DECODE_LSE_OVERRIDE = _zero_cp_n, ATTN0["lse"]
    else:
        dsa._DECODE_LSE_CP_OVERRIDE, dsa._DECODE_LSE_OVERRIDE = ATTN0["cp"], ATTN0["lse"]


# ------------------------------------------------------------------------------------------------- plan 29 step 1


def _site_mirror(q, q_idx, wts, w, lat, pk, base_r, start, given, C, cp, ag, rs, chunks, collect=False):
    """Plan 29 step 1: `dsa.cp_decode`'s level-2 site on a multi-request block (B = R n rows, n = N, R > 1; fuse 2 with
    the select kernels and the scores in the local kernel: the op sequence `cp_decode` traces at that level, its
    debug-only and dead values left out) with substitution points. `given` holds stage outputs fed as region inputs
    (the values a collect run computed):
      "pkc"           the torch page gather `arena_pk_ctx` removed (arm P);
      "sel", "cand"   the local select calls (and their slices / cats) removed (S);
      "keepf"         the candidate all-gather and the merge calls (and their slices / cat) removed (M);
      "o_part", "st"  the 64-head attention calls (with q_lat and its all-gather, which feed only them) removed (A).
    chunks: the select / merge calls' row chunks (the served site: `dsa.cp_select_row_chunks(B)`; arm Ks: two 8-row
    chunks at B 16). -> (o, sel, keepf) in every arm, so every stage that is not given stays live; collect: + (pkc,
    cand, o_part, st), the givens."""
    B, Hl, _ = q.shape
    n = N
    base, rank = dsa.cp_split_base(base_r, cp)
    Pl = dsa.cp_local_pages(C, cp) * dsa.PK_PAGE
    pbase_tok = torch.div(base, dsa.stripe(cp), rounding_mode="floor") * dsa.ARENA_PAGE
    pkc = None
    if "sel" in given:
        sel, cand = given["sel"], given["cand"]
    else:
        pkc = given["pkc"] if "pkc" in given else dsa.arena_pk_ctx(pk, pbase_tok.view(B // n, n)[:, 0], Pl)
        assert all(i % n == 0 and j % n == 0 for i, j in chunks), ("select chunks split a request", B, n, chunks)
        qb = q_idx.to(torch.bfloat16)
        outs = [dsa._cp_select_call(2, *dsa._row_chunk((qb, wts), i, j, B), pkc if (i, j) == (0, B) else
                                    pkc[i // n:j // n], *dsa._row_chunk((base_r, start), i, j, B), cp=cp, debug=0)
                for i, j in chunks]
        sel, cand = dsa._cat_rows([o[0] for o in outs]), dsa._cat_rows([o[1] for o in outs])
    if "keepf" in given:
        keepf = given["keepf"]
    else:
        g = ag(cand).view(cp, B, 2, dsa.TOPK_POOLS)  # rank order
        keepf = dsa._cat_rows([dsa._cp_select_call(1, g.reshape(-1) if (i, j) == (0, B) else g[:, i:j].reshape(-1),
                                                   *dsa._row_chunk((base_r,), i, j, B), cp=cp, debug=0)
                               for i, j in chunks])
    if "o_part" in given:
        o_part, st = given["o_part"], given["st"]
    else:
        q_lat = torch.einsum("bhd,hdr->bhr", q, w["w_uk"]) * dsa.SCALE
        qa = ag(q_lat.contiguous()).view(cp, B, Hl, dsa.KV_LORA).permute(1, 0, 2, 3).reshape(B, cp * Hl, dsa.KV_LORA)
        outs, sts = [], []
        for i in range(0, B, dsa.CP_DECODE_ROWS):
            j = min(B, i + dsa.CP_DECODE_ROWS)
            ins = (qa, sel, keepf, base_r, start) if j - i == B else tuple(
                t[i:j] for t in (qa, sel, keepf, base_r, start))
            o_i, st_i = dsa.decode_attn_lse_cp(ins[0], lat.view(lat.shape[0] // dsa.KPOOL, dsa.KPOOL * dsa.KV_LORA),
                                               *ins[1:], cp)
            outs.append(o_i)
            sts.append(st_i.view(2, j - i, cp * Hl))
        o_part = outs[0] if len(outs) == 1 else torch.cat(outs)  # [B, H, 512] bf16
        st = sts[0] if len(sts) == 1 else torch.cat(sts, 1)  # [2, B, H]
    lse_r = torch.log(st[1]) - st[0]  # [B, H] fp32
    la = ag(lse_r.unsqueeze(0).contiguous()).view(cp, B, cp * Hl)  # stripe order
    mx = la.max(0).values
    tot = torch.exp(la[0] - mx)
    for r in range(1, cp):  # fixed stripe order
        tot = tot + torch.exp(la[r] - mx)
    lse = mx + torch.log(tot)
    wgt = torch.exp(lse_r - lse)  # [B, H]
    contrib = (o_part.float() * wgt[..., None]).view(B, cp, Hl, dsa.KV_LORA).permute(1, 0, 2, 3).contiguous()
    o_lat = rs(contrib.view(cp * B, Hl * dsa.KV_LORA)).view(B, Hl, dsa.KV_LORA)
    o = torch.einsum("bhr,hvr->bhv", o_lat.to(lat.dtype), w["w_uv"])
    if collect:
        return o, sel, keepf, pkc, cand, o_part, st
    return o, sel, keepf


# one function (code object, so its own compiled graphs) per arm; the givens follow `start` in this order
GIVEN = {"K": (), "P": ("pkc",), "S": ("sel", "cand"), "M": ("sel", "cand", "keepf"),
         "A": ("sel", "cand", "keepf", "o_part", "st"), "N": (), "Ks": ()}


def _arm_Kx(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs, chunks):
    return _site_mirror(q, q_idx, wts, w, lat, pk, base_r, start, {}, C, cp, ag, rs, chunks, collect=True)


def _arm_K(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs, chunks):
    return _site_mirror(q, q_idx, wts, w, lat, pk, base_r, start, {}, C, cp, ag, rs, chunks)


def _arm_P(q, q_idx, wts, w, lat, pk, base_r, start, pkc, C, cp, ag, rs, chunks):
    return _site_mirror(q, q_idx, wts, w, lat, pk, base_r, start, {"pkc": pkc}, C, cp, ag, rs, chunks)


def _arm_S(q, q_idx, wts, w, lat, pk, base_r, start, sel, cand, C, cp, ag, rs, chunks):
    return _site_mirror(q, q_idx, wts, w, lat, pk, base_r, start, {"sel": sel, "cand": cand}, C, cp, ag, rs, chunks)


def _arm_M(q, q_idx, wts, w, lat, pk, base_r, start, sel, cand, keepf, C, cp, ag, rs, chunks):
    return _site_mirror(q, q_idx, wts, w, lat, pk, base_r, start, {"sel": sel, "cand": cand, "keepf": keepf}, C, cp,
                        ag, rs, chunks)


def _arm_A(q, q_idx, wts, w, lat, pk, base_r, start, sel, cand, keepf, o_part, st, C, cp, ag, rs, chunks):
    return _site_mirror(q, q_idx, wts, w, lat, pk, base_r, start, {"sel": sel, "cand": cand, "keepf": keepf,
                                                                   "o_part": o_part, "st": st}, C, cp, ag, rs, chunks)


def _arm_N(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs, chunks):
    """K under its own code object, traced and called with `attn_state("noattn_n")`."""
    return _site_mirror(q, q_idx, wts, w, lat, pk, base_r, start, {}, C, cp, ag, rs, chunks)


def _arm_Ks(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs, chunks):
    """K under its own code object, with the forced chunks."""
    return _site_mirror(q, q_idx, wts, w, lat, pk, base_r, start, {}, C, cp, ag, rs, chunks)


ARM_FNS = {"K": _arm_K, "P": _arm_P, "S": _arm_S, "M": _arm_M, "A": _arm_A, "N": _arm_N, "Ks": _arm_Ks}
SPLIT_B = {"split24": 24, "split16": 16, "gp24": 24}
SPLIT_ARMS = {"split24": ("K", "P", "S", "M", "A", "N"), "split16": ("K", "P", "S", "M", "A", "Ks"), "gp24": ("K", "P")}
SPLIT_PAIRS = {"split24": [("K", "P"), ("P", "S"), ("S", "M"), ("M", "A"), ("K", "N")],
               "split16": [("K", "P"), ("P", "S"), ("S", "M"), ("M", "A"), ("Ks", "K")],
               "gp24": [("K", "P")]}
KS_CHUNKS = ((0, 8), (8, 16))  # arm Ks: the 16-row block's select / merge calls as two 8-row calls
CONS_CORR_MS = 0.05  # plan 29's frozen correction: CONS = PAIR - 0.05 ms (the forced 8-row calls' 2-bit radix passes)
K24_RANGE_MS = (1.55, 1.90)  # plan 29's validity: K at 24 x 786k (j70: 1.729)
GO_R24_MS, KILL_R24_MS = 0.25, 0.12  # the lead's frozen step-1 lines (12-21T21:28Z), per 24-row site


# ------------------------------------------------------------------------------------------------- plan 40 step 1


def _epilogue40(o_part, st, w, lat, ag, rs, B, Hl, cp):
    """Plan 40: `_site_mirror`'s (and `cp_decode`'s) tail after the attention, op for op: the lse combine over the
    stripe (its all-gather), the weighted partials' reduce-scatter, w_uv -> o [B, Hl, 256]."""
    lse_r = torch.log(st[1]) - st[0]  # [B, H] fp32
    la = ag(lse_r.unsqueeze(0).contiguous()).view(cp, B, cp * Hl)  # stripe order
    mx = la.max(0).values
    tot = torch.exp(la[0] - mx)
    for r in range(1, cp):  # fixed stripe order
        tot = tot + torch.exp(la[r] - mx)
    lse = mx + torch.log(tot)
    wgt = torch.exp(lse_r - lse)  # [B, H]
    contrib = (o_part.float() * wgt[..., None]).view(B, cp, Hl, dsa.KV_LORA).permute(1, 0, 2, 3).contiguous()
    o_lat = rs(contrib.view(cp * B, Hl * dsa.KV_LORA)).view(B, Hl, dsa.KV_LORA)
    return torch.einsum("bhr,hvr->bhv", o_lat.to(lat.dtype), w["w_uv"])


SITEK = {}  # plan 40: the one-program site kernels' `wrap_nki` callers (`_site40_kernels`, built outside tracing)


def _site40_kernels(serial: bool = False):
    if "pipe" not in SITEK or (serial and "serial" not in SITEK):
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from merlin.serving.glm5_flash.neuron.ops import dsa_cp_site_nki as SK

        assert "p40s1.1" in SK.cp_site_tkg.__doc__
        if "pipe" not in SITEK:
            SITEK["pipe"] = wrap_nki(nki.jit(SK.cp_site_tkg))
        if serial and "serial" not in SITEK:
            SITEK["serial"] = wrap_nki(nki.jit(SK.cp_site_serial_tkg))
    return SITEK


def _site40(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs, which):
    """Plan 40 step 1: the level-2 site as ONE NKI program (`dsa_cp_site_nki`): the q path (w_uk, the all-gather
    stand-in of q_lat), one kernel call (in-kernel pk gather, select, compaction, candidates, the candidate
    all-gather's stand-in, merge, 64-head attention of every row), `_epilogue40` -> (o, sel, keepf), the mirror's
    tuple."""
    B, Hl, _ = q.shape
    Pl = dsa.cp_local_pages(C, cp) * dsa.PK_PAGE
    q_lat = torch.einsum("bhd,hdr->bhr", q, w["w_uk"]) * dsa.SCALE
    qa = ag(q_lat.contiguous()).view(cp, B, Hl, dsa.KV_LORA).permute(1, 0, 2, 3).reshape(B, cp * Hl, dsa.KV_LORA)
    latv = lat.view(lat.shape[0] // dsa.KPOOL, dsa.KPOOL * dsa.KV_LORA)
    o_part, stf, sel, keepf = SITEK[which][2](q_idx.to(torch.bfloat16), wts, pk.view(-1, 4096), base_r, start, qa,
                                              latv, cp=cp, n=N, Pl=Pl)
    o = _epilogue40(o_part, stf.view(2, B, cp * Hl), w, lat, ag, rs, B, Hl, cp)
    return o, sel, keepf


def _arm_SITE(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs):
    """Plan 40 SITE24 / SITE16: the pipelined one-program site."""
    return _site40(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs, "pipe")


def _arm_SITEs(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs):
    """Plan 40 (information): the same program with its lanes emitted serially (no cross-stage interleaving)."""
    return _site40(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs, "serial")


def _arm_L0(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs):
    """Plan 40 (information, 131k): the served site at the gate's level (level 0 below Pl 8192), its own code object."""
    return dsa.cp_decode(q, q, q_idx, wts, w, lat, pk, base_r, start, C, N, ag, rs, cp)[0]


P40_B = {"p40b24": 24, "p40b16": 16}
P40_MAIN = "p40b24:786432"  # the frozen lines' case
P40_BITWISE = ("p40b24:786432", "p40b24:131072")  # the frozen bitwise-first cases (any difference: KILL)
P40_K_RANGE_MS = (1.55, 1.95)  # the lead's frozen validity: the current site (K) at 24 x 786k in this job
P40_GO_MS, P40_KILL_MS = 1.00, 1.30  # frozen: GO SITE24 <= 1.00 ms, KILL >= 1.30 ms at 24 x 786k
P40_MIN_ROUNDS = 2  # frozen: at least 2 valid rounds, else the timing lines are not evaluated
SITES_ITER = 14  # CP decode sites per verify iteration (11 DSA layers + 3 MTP passes)


def prepare40(kind: str, C: int, a, res: dict) -> dict:
    """Plan 40 phase 1: at bucket C on the B-row block's inputs (`cp_decode_fuse_case_inputs`, rank 3, deep rows,
    B / 4 requests at distinct bases): the served site (`dsa.cp_decode` at the gate's level), j91's level-2 mirror K
    (the current site at fuse 2: page gather, select calls per <= 16-row chunk, stand-in all-gather, merge calls, 4-row
    attention calls) and SITE (the one-program site; SITEs, its serial emission, when asked), each compiled (first
    call) and checked: SITE's (o, sel, keepf) bitwise K's, SITE and K repeat bit for bit (two more calls each), K
    bitwise the served site where the gate runs level 2 (information at level 0: the served site's o vs K's)."""
    B = P40_B[kind]
    name = f"{kind}:{C}"
    Pl = dsa.cp_local_pages(C, CP) * dsa.PK_PAGE
    kern = bool(dsa.cp_select_uses_kernel(B, Pl, CP))
    level = int(dsa._fuse_level(None, kern, B, N, Pl))
    chunks = dsa.cp_select_row_chunks(B)
    rec = res["cases"].setdefault(name, {"kind": kind, "C": C, "B": B, "n": N, "Pl": Pl, "compile_s": {}, "kern": kern,
                                         "served_level": level, "chunks": [list(x) for x in chunks]})
    dargs, _ = _inputs(C, B, rec)
    kw = dict(C=C, cp=CP, ag=functools.partial(_ag_local, cp=CP), rs=functools.partial(_rs_local, cp=CP, rank=RANK))
    attn_state("real")
    serial = bool(a.p40_serial) and name == P40_MAIN
    _site40_kernels(serial)  # built outside any traced region
    rec["kernel_doc_rev"] = "p40s1.1"
    served = runtime.compile(functools.partial(_arm_L0, **kw))
    o_srv = _first(served, dargs, name, "served", rec)
    arms = {"K": runtime.compile(functools.partial(_arm_K, chunks=chunks, **kw)),
            "SITE": runtime.compile(functools.partial(_arm_SITE, **kw))}
    if serial:
        arms["SITEs"] = runtime.compile(functools.partial(_arm_SITEs, **kw))
    outs = {arm: _first(fn, dargs, name, arm, rec) for arm, fn in arms.items()}
    Ko, So = outs["K"], outs["SITE"]
    checks = rec["checks"] = {}
    detail = rec["check_detail"] = {}
    checks["SITE_bitwise_K"] = all(bits(x, y) for x, y in zip(So, Ko))
    detail["SITE_vs_K_ndiff"] = dict(zip(("o", "sel", "keepf"), (_ndiff(x, y) for x, y in zip(So, Ko))))
    if level == 2:  # the lead's 17:50Z clarification: where the served site runs level 2, SITE bitwise it directly
        checks["K_bitwise_served"] = bits(Ko[0], o_srv)
        checks["SITE_bitwise_served"] = bits(So[0], o_srv)
        detail["SITE_vs_served_o_ndiff"] = _ndiff(So[0], o_srv)
    else:  # the served site runs level 0 here (torch scores): information only
        detail["served_level0_o_rel_vs_K"] = runtime.rel_err(o_srv.float(), Ko[0].float())
        detail["served_level0_o_bitwise_K"] = bits(o_srv, Ko[0])
    for arm in ("K", "SITE"):
        reps = [arms[arm](*dargs) for _ in range(2)]
        checks[f"{arm}_repeats_bitwise"] = all(bits(x.cpu(), y) for r in reps for x, y in zip(r, outs[arm]))
    if serial:
        checks["SITEs_bitwise_SITE"] = all(bits(x, y) for x, y in zip(outs["SITEs"], So))
    checks["finite"] = bool(torch.isfinite(Ko[0].float()).all()) and bool(torch.isfinite(So[0].float()).all())
    rec["selected"] = [int((Ko[1][b] >= 0).sum()) for b in range(B)]
    rec["kept"] = [int((Ko[2][b] > 0).sum()) for b in range(B)]
    ok = all(checks.values())
    rec["checks_ok"] = bool(ok)
    log(f"{name} (served level {level}, chunks {chunks}) checks: {'PASS' if ok else 'FAIL'} {json.dumps(checks)}; "
        f"detail {json.dumps(detail, default=str)}; kept per row {rec['kept']}")
    if not ok:  # print both sides of a mismatch (the first differing rows)
        for k, (x, y) in zip(("o", "sel", "keepf"), zip(So, Ko)):
            if not bits(x, y):
                diff = (x.contiguous().view(torch.uint8).view(x.shape[0], -1) !=
                        y.contiguous().view(torch.uint8).view(y.shape[0], -1)).any(1)
                rows = [int(r) for r in torch.nonzero(diff).flatten()[:4]]
                log(f"{name} MISMATCH {k}: rows {rows}; SITE {x[rows[:1]].flatten()[:8].tolist()} vs K "
                    f"{y[rows[:1]].flatten()[:8].tolist()}")
    res["ok"] = res["ok"] and ok
    if level != 2:
        arms["L0"] = served
    return dict(name=name, arms=arms, dargs=dargs, rec=rec, state={},
                pairs=[("K", "SITE")] + ([("SITEs", "SITE"), ("K", "SITEs")] if serial else [])
                + ([("L0", "SITE")] if level != 2 else []))


def _p40_bitwise_ok(rec: dict) -> bool:
    """Plan 40's frozen BITWISE FIRST line on one case: SITE's (o, sel, keepf) bitwise K's, SITE and K repeat bit for
    bit (the mirror against the served site is the validity of the control, not this line)."""
    ck = rec.get("checks") or {}
    return bool(ck.get("SITE_bitwise_K") and ck.get("SITE_repeats_bitwise") and ck.get("K_repeats_bitwise")
                and ck.get("SITE_bitwise_served", True))


def readings40(res: dict) -> dict:
    """Plan 40's frozen lines (the lead's 17:05Z freeze) from the cases: BITWISE FIRST (SITE bitwise K at 24 x 786k
    and 24 x 131k, repeat calls bit for bit: any difference is a KILL before timing), VALIDITY (K at 24 x 786k inside
    1.55-1.95 ms, >= 2 valid rounds), GO SITE24 <= 1.00 ms, KILL >= 1.30 ms, between: the lead's call; T = j91's
    statistic (per arm the median over counting rounds of the pipelined per-call time); savings: the median of the
    rounds' paired K - SITE, per site and x 14 sites per verify iteration."""
    cs = res["cases"]

    def summ(nm):
        return (cs.get(nm) or {}).get("summary") or {}

    def T(nm, arm):
        return _ms(summ(nm).get(arm, {}).get("pipelined_us"))

    def D(nm, x, y):
        return _ms(summ(nm).get(f"diff_{x}_minus_{y}", {}).get("pipelined_us"))

    out = {"cases": {}}
    for nm, rec in cs.items():
        if rec.get("kind") in P40_B:
            s = summ(nm)
            out["cases"][nm] = dict(checks_ok=rec.get("checks_ok"), counting_rounds=s.get("counting_rounds"),
                                    rounds=s.get("rounds"),
                                    T_ms={arm: T(nm, arm) for arm in ("K", "SITE", "SITEs", "L0") if arm in s},
                                    saving_per_site_ms=D(nm, "K", "SITE"),
                                    saving_vs_served_L0_ms=D(nm, "L0", "SITE") if "L0" in s else None,
                                    serial_minus_pipe_ms=D(nm, "SITEs", "SITE") if "SITEs" in s else None)
    bitwise = {nm: ((cs.get(nm) or {}).get("checks") or {}) for nm in P40_BITWISE}
    errored = [nm for nm in P40_BITWISE if (cs.get(nm) or {}).get("error") or not bitwise[nm]]
    bw_ok = all(_p40_bitwise_ok(cs.get(nm) or {}) for nm in P40_BITWISE)
    served_ok = ((cs.get(P40_MAIN) or {}).get("checks") or {}).get("K_bitwise_served")
    out["bitwise_first"] = {nm: {k: c.get(k) for k in ("SITE_bitwise_K", "SITE_bitwise_served", "SITE_repeats_bitwise",
                                                       "K_repeats_bitwise")} for nm, c in bitwise.items()}
    k24, s24, cnt = T(P40_MAIN, "K"), T(P40_MAIN, "SITE"), summ(P40_MAIN).get("counting_rounds") or 0
    sav = D(P40_MAIN, "K", "SITE")
    out.update(K24_ms=k24, SITE24_ms=s24, counting_rounds=cnt, saving_per_site_ms=sav,
               saving_per_24row_iteration_ms=None if sav is None else round(sav * SITES_ITER, 3))
    s16 = out["cases"].get("p40b16:786432") or {}
    sv16 = s16.get("saving_per_site_ms")
    out["saving_per_16row_iteration_ms_at_786k"] = None if sv16 is None else round(sv16 * SITES_ITER, 3)
    l16 = out["cases"].get("p40b16:131072") or {}
    sl16 = l16.get("saving_vs_served_L0_ms")
    out["saving_per_16row_iteration_ms_at_131k_vs_served_L0"] = None if sl16 is None else round(sl16 * SITES_ITER, 3)
    out["K_bitwise_served_24x786k"] = served_ok
    if errored:
        out["verdict"] = f"ERROR (no verdict: {errored} missing, or failed before their checks)"
    elif not bw_ok:
        out["verdict"] = "KILL (bitwise first: SITE not bit for bit the current site, or a repeat call differs)"
    elif not served_ok:
        out["verdict"] = "INVALID (the control K is not bit for bit the served site at 24 x 786k)"
    elif cnt < P40_MIN_ROUNDS or k24 is None or s24 is None:
        out["verdict"] = f"NOT EVALUATED ({cnt} valid rounds < {P40_MIN_ROUNDS}: the timing lines are not evaluated)"
    elif not P40_K_RANGE_MS[0] <= k24 <= P40_K_RANGE_MS[1]:
        out["verdict"] = f"INVALID (K at 24 x 786k = {k24} ms outside {P40_K_RANGE_MS})"
    elif s24 <= P40_GO_MS:
        out["verdict"] = "GO"
    elif s24 >= P40_KILL_MS:
        out["verdict"] = "KILL"
    else:
        out["verdict"] = "BETWEEN (the lead's call)"
    return out


def _zero_cp_n(q_lat, lat_rows, sel, keep, base_r, start, cp):
    """Plan 29 arm N (the lead's fix of j70's site_noattn): an attention call's outputs with its shapes, zeros computed
    from (q_lat, sel, keep), so the select calls, the candidate all-gather and the merge calls stay live: o_lat 0 [B, H,
    512] bf16, stats [2, B H] fp32 = (-max 0, sum 1)."""
    B, H = q_lat.shape[0], q_lat.shape[1]
    zr = (sel[:, :1].to(torch.float32) + keep[:, :1]) * 0.0  # [B, 1]
    z = (q_lat[..., 0].float() * 0.0 + zr).reshape(1, B * H)
    return q_lat * 0.0, torch.cat([z, z + 1.0], 0)


def _gath(pk, base_r, C, cp):
    """Plan 29 "gath24": `cp_decode`'s torch page gather alone (`arena_pk_ctx` of the block's R = B / N requests)."""
    B = base_r.shape[0]
    base, _ = dsa.cp_split_base(base_r, cp)
    Pl = dsa.cp_local_pages(C, cp) * dsa.PK_PAGE
    pbase_tok = torch.div(base, dsa.stripe(cp), rounding_mode="floor") * dsa.ARENA_PAGE
    return dsa.arena_pk_ctx(pk, pbase_tok.view(B // N, N)[:, 0], Pl)


def _sel16(q_idx, wts, pkc, base_r, start, cp):
    """Plan 29 "sel16": one 16-row `cp_local_select_qk_tkg` call (the site's select call) -> (sel, cand)."""
    return dsa._cp_select_call(2, q_idx.to(torch.bfloat16), wts, pkc, base_r, start, cp=cp, debug=0)


def _cand16(sc, base_r, start, cp):
    """Plan 29 "cand16": `cp_local_select_cand_tkg` on sel16's own scores (the selection without the scores)."""
    return dsa._cp_select_call(0, sc, base_r, start, cp=cp, debug=0, cand=1)


def _null(base_r):
    """Plan 29 "null" (information): a region with one trivial op, the per-launch floor that every kernel-only region's
    pipelined time also carries."""
    return base_r + 1


GK = {}  # plan 29: the bench-only gather kernel's `wrap_nki` caller and module (`_gk_kernel`, built outside tracing)


def _gk_kernel():
    if "k" not in GK:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from merlin.serving.glm5_flash.bench import cp_site_gather_nki as gkm

        assert "p29s1.1" in gkm.cp_site_gather_tkg.__doc__
        GK.update(k=wrap_nki(nki.jit(gkm.cp_site_gather_tkg)), m=gkm)
    return GK["k"], GK["m"]


def _gk_dbg(pk, base_r, C, cp):
    """Plan 29 "gk24" debug=1: the gathered blocks in `arena_pk_ctx`'s layout [R, Pl, 128] (the bytes check)."""
    return GK["k"][2](pk.view(-1, GK["m"].ROW), base_r, cp=cp, n=N, Pl=dsa.cp_local_pages(C, cp) * dsa.PK_PAGE,
                      debug=1)


def _gk_run(pk, base_r, C, cp):
    """Plan 29 "gk24": the gathers with the checksum output only (the timed form)."""
    return GK["k"][2](pk.view(-1, GK["m"].ROW), base_r, cp=cp, n=N, Pl=dsa.cp_local_pages(C, cp) * dsa.PK_PAGE,
                      debug=0)


def gk_checksum(pkc, Pl: int):
    """The CPU expectation of `_gk_run`'s output from `arena_pk_ctx`'s pkc [R, Pl, 128]: [2 x 128, NBLK] fp32, per
    program p, block (request jl, block kb) and partition: its row's first + last element."""
    R = pkc.shape[0]
    NT, Rp = Pl // 128, R // 2
    NB = NT // 32
    out = torch.zeros(256, Rp * NB)
    for p in range(2):
        for jl in range(Rp):
            blk = pkc[p * Rp + jl].view(128, NT, 128).float()
            for kb in range(NB):
                b = blk[:, kb * 32:(kb + 1) * 32, :].reshape(128, -1)
                out[p * 128:(p + 1) * 128, jl * NB + kb] = b[:, 0] + b[:, -1]
    return out


def _med_us(ws, key):
    return None if not ws else round(1e3 * statistics.median(w[key] for w in ws), 1)


def bits(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.contiguous().view(torch.uint8).equal(
        b.contiguous().view(torch.uint8))


def _pz(c):
    return torch.where(c == 0, torch.zeros_like(c), c)


def _with_kernels(ks, fn):
    """fn with `dsa._CP_FUSE_KERNELS` = ks while it is traced and called (the "old" arm)."""
    def g(*a):
        prev = dsa._CP_FUSE_KERNELS
        dsa._CP_FUSE_KERNELS = ks
        try:
            return fn(*a)
        finally:
            dsa._CP_FUSE_KERNELS = prev
    return g


def _graphs() -> int:
    try:
        return int(torch._dynamo.utils.counters["stats"]["unique_graphs"])
    except Exception:  # noqa: BLE001
        return -1


def prepare(kind: str, C: int, a, kold, res: dict) -> dict:
    """Phase 1: one case's arms compiled (first call) and checked."""
    B = 16 if kind == "b16" else 4
    name = f"{kind}:{C}"
    rec = res["cases"].setdefault(name, {"kind": kind, "C": C, "B": B, "n": N, "Pl": dsa.cp_local_pages(C, CP) * 512})
    rec["qk_in_kernel"] = bool(dsa._qk_ok(B, N, rec["Pl"]))
    q, q_idx, wts, lat, pk, base_r, starts = ST.cp_decode_fuse_case_inputs(CP, HL, RANK, SEED, C, B)
    start = torch.tensor(starts[0], dtype=torch.int32)
    rec["starts"] = starts[0]
    rec["base_r"] = base_r.tolist()
    dev = runtime.device(0)
    W = {k: v.to(dev) for k, v in WEIGHTS.items()}
    dargs = [t.to(dev) for t in (q, q_idx, wts)] + [W] + [t.to(dev) for t in (lat, pk, base_r, start)]
    ag = functools.partial(_ag_local, cp=CP)
    rs = functools.partial(_rs_local, cp=CP, rank=RANK)
    site = functools.partial(ST._cp_decode_fuse_region, C=C, cp=CP, ag=ag, rs=rs)
    if kind == "b16":
        arms = {"u": runtime.compile(functools.partial(site, fuse=0)),
                "f2": runtime.compile(functools.partial(site, fuse=2))}
        if C in a.level1:
            arms["f1"] = runtime.compile(functools.partial(site, fuse=1))
    else:
        old_ks = (dsa._CP_FUSE_KERNELS[0], kold, dsa._CP_FUSE_KERNELS[2])
        arms = {"old": _with_kernels(old_ks, runtime.compile(functools.partial(
                    _site_old, C=C, cp=CP, ag=ag, rs=rs, fuse=2))),
                "new": runtime.compile(functools.partial(site, fuse=2))}
    outs, ok = {}, True
    rec["compile_s"] = {}
    for arm, fn in arms.items():
        t = time.time()
        log(f"{name} {arm}: compile + first call")
        outs[arm] = fn(*dargs).cpu()
        rec["compile_s"][arm] = round(time.time() - t, 1)
        log(f"{name} {arm}: done in {rec['compile_s'][arm]} s")
    checks = rec["checks"] = {}
    if kind == "b16":
        u = outs["u"].float()
        for arm in [x for x in arms if x != "u"]:
            f = outs[arm].float()
            fin = bool(torch.isfinite(f).all())
            e = runtime.rel_err(f, u)
            exact = arm == "f1" or not rec["qk_in_kernel"]
            good = fin and (bits(outs[arm], outs["u"]) if exact else e <= TOL)
            checks[f"o_{arm}_vs_u"] = dict(rel=e, finite=fin, bitwise=bits(outs[arm], outs["u"]), limit="bitwise"
                                           if exact else TOL, ok=good)
            ok &= good
        again = arms["f2"](*dargs).cpu()
        checks["f2_deterministic"] = bits(again, outs["f2"])
        ok &= checks["f2_deterministic"]
        if rec["qk_in_kernel"] and C in a.qk_debug:  # the standalone kernel, its debug outputs against the CPU contract
            R = B // N
            pbase = torch.div(dsa.cp_split_base(base_r, CP)[0], dsa.stripe(CP), rounding_mode="floor") * dsa.ARENA_PAGE
            pkc = dsa.arena_pk_ctx(pk, pbase.view(R, N)[:, 0], rec["Pl"])  # cp_decode's gather
            qb = q_idx.to(torch.bfloat16)
            kf = runtime.compile(functools.partial(_qk_region, cp=CP))
            t = time.time()
            log(f"{name} qk_debug: compile + first call")
            sel, cand, sc, pick = (x.cpu() for x in kf(qb.to(dev), wts.to(dev), pkc.to(dev), base_r.to(dev),
                                                         start.to(dev)))
            rec["compile_s"]["qk_debug"] = round(time.time() - t, 1)
            e_sc = dsa.cp_local_select_qk_ref(qb, wts, pkc, base_r, start, CP, debug=1)[2]
            rel = ((sc - e_sc).norm(dim=1) / e_sc.norm(dim=1).clamp_min(1e-30)).max().item()
            o_sel, o_cand, o_pick = dsa.cp_local_select_ref(sc, base_r, start, CP, debug=1, cand=1)
            k = dict(scores_rel_max=rel, scores_ok=rel <= SC_REL, sel_exact=bits(sel, o_sel),
                     pick_exact=bits(pick, o_pick), cand_exact=bits(_pz(cand), _pz(o_cand)),
                     n_sel=[int((sel[b] >= 0).sum()) for b in range(B)])
            k["ok"] = k["scores_ok"] and k["sel_exact"] and k["pick_exact"] and k["cand_exact"]
            if not k["ok"]:
                k["detail"] = dict(sel_diff=int((sel != o_sel).sum()), pick_diff=int((pick != o_pick).sum()),
                                   cand_diff=int((_pz(cand) != _pz(o_cand)).sum()),
                                   sc_rel_rows=((sc - e_sc).norm(dim=1) / e_sc.norm(dim=1).clamp_min(1e-30)).tolist())
            checks["qk_kernel_debug"] = k
            ok &= k["ok"]
    else:
        checks["o_new_vs_old_bitwise"] = bits(outs["new"], outs["old"])
        ok &= checks["o_new_vs_old_bitwise"]
    rec["checks_ok"] = bool(ok)
    log(f"{name} checks: {'PASS' if ok else 'FAIL'} {json.dumps(checks, default=str)[:1500]}")
    res["ok"] = res["ok"] and ok
    return dict(name=name, arms=arms, dargs=dargs, rec=rec)


def _inputs(C: int, B: int, rec: dict):
    """The B-row block's inputs at bucket C (`selftest.cp_decode_fuse_case_inputs`: rank RANK, deep rows, B / 4
    requests at distinct bases) on the device: (q, q_idx, wts, W, lat, pk, base_r, start) and the CPU copies."""
    q, q_idx, wts, lat, pk, base_r, starts = ST.cp_decode_fuse_case_inputs(CP, HL, RANK, SEED, C, B)
    start = torch.tensor(starts[0], dtype=torch.int32)
    rec["starts"], rec["base_r"] = starts[0], base_r.tolist()
    dev = runtime.device(0)
    W = {k: v.to(dev) for k, v in WEIGHTS.items()}
    cpu = (q, q_idx, wts, WEIGHTS, lat, pk, base_r, start)
    return [x.to(dev) for x in (q, q_idx, wts)] + [W] + [x.to(dev) for x in (lat, pk, base_r, start)], cpu


def _first(fn, args, name: str, arm: str, rec: dict):
    t = time.time()
    log(f"{name} {arm}: compile + first call")
    out = fn(*args)
    out = tuple(x.cpu() for x in out) if isinstance(out, tuple) else out.cpu()
    rec["compile_s"][arm] = round(time.time() - t, 1)
    log(f"{name} {arm}: done in {rec['compile_s'][arm]} s")
    return out


ATTN_FORMS = {"a6x4": (4, 6), "a12x2": (2, 12), "a4x4": (4, 4), "a8x2": (2, 8), "a1x4": (4, 1)}  # rows, calls


def prepare_attn(C: int, a, res: dict) -> dict:
    """Plan 27 phase 1: the attention-only regions (ATTN_FORMS) on the B 24 block's level-2 inputs at bucket C,
    compiled and checked."""
    B = 24
    name = f"attn:{C}"
    Pl = dsa.cp_local_pages(C, CP) * dsa.PK_PAGE
    rec = res["cases"].setdefault(name, {"kind": "attn", "C": C, "B": B, "n": N, "Pl": Pl, "compile_s": {}})
    if not dsa._qk_ok(B, N, Pl):
        raise ValueError(f"{name}: the level-2 select needs Pl >= {dsa.CP_FUSE_SCORES_MIN_POOLS}, got {Pl}")
    dargs, cpu = _inputs(C, B, rec)
    attn_state("real")
    ag = functools.partial(_ag_local, cp=CP)
    pre = runtime.compile(functools.partial(_pre_attn, C=C, cp=CP, ag=ag))
    t = time.time()
    log(f"{name} pre_attn: compile + first call")
    qa, sel, keepf = pre(*dargs)
    rec["compile_s"]["pre_attn"] = round(time.time() - t, 1)
    lat = dargs[4]
    latv = lat.view(lat.shape[0] // dsa.KPOOL, dsa.KPOOL * dsa.KV_LORA)
    aargs = [qa, latv, sel, keepf, dargs[6], dargs[7]]
    arms = {k: runtime.compile(functools.partial(_attn_rows, cp=CP, rows=r, calls=c)) for k, (r, c) in
            ATTN_FORMS.items()}
    outs = {arm: _first(fn, aargs, name, arm, rec) for arm, fn in arms.items()}
    rec["shapes"] = {k: [list(t.shape), str(t.dtype)] for k, t in zip(
        ("q", "q_idx", "wts", "lat", "pk", "base_r", "start", "qa", "lat_rows", "sel", "keepf"),
        dargs[:3] + dargs[4:] + [qa, latv, sel, keepf])}
    rec["kept"] = [int((keepf[b] > 0).sum()) for b in range(B)]
    rec["selected"] = [int((sel[b] >= 0).sum()) for b in range(B)]
    o6, s6 = outs["a6x4"]
    checks = rec["checks"] = {}
    checks["finite"] = all(bool(torch.isfinite(x.float()).all()) for oo in outs.values() for x in oo)
    again = arms["a6x4"](*aargs)
    checks["a6x4_deterministic"] = bits(again[0].cpu(), o6) and bits(again[1].cpu(), s6)
    checks["a4x4_bitwise_a6x4"] = bits(outs["a4x4"][0], o6[:16]) and bits(outs["a4x4"][1], s6[:, :16].contiguous())
    checks["a1x4_bitwise_a6x4"] = bits(outs["a1x4"][0], o6[:4]) and bits(outs["a1x4"][1], s6[:, :4].contiguous())
    checks["a12x2_bitwise_a6x4"] = bits(outs["a12x2"][0], o6) and bits(outs["a12x2"][1], s6)  # (information)
    checks["a8x2_bitwise_a4x4"] = bits(outs["a8x2"][0], outs["a4x4"][0])  # (information)
    checks["a12x2_rel_a6x4"] = runtime.rel_err(outs["a12x2"][0].float(), o6.float())
    qc, sc_, kc, lc = qa.cpu(), sel.cpu(), keepf.cpu(), latv.cpu()
    br, st = cpu[6], cpu[7]
    ref = torch.cat([dsa.decode_lse_cp_reference(qc[i:i + 4], lc, sc_[i:i + 4], kc[i:i + 4], br[i:i + 4],
                                                 st[i:i + 4], CP)[0].float() for i in range(0, B, 4)])
    checks["a6x4_rel_cpu_fp32"] = runtime.rel_err(o6.float(), ref)
    ok = (checks["finite"] and checks["a6x4_deterministic"] and checks["a4x4_bitwise_a6x4"]
          and checks["a1x4_bitwise_a6x4"] and checks["a6x4_rel_cpu_fp32"] <= TOL)
    rec["checks_ok"] = bool(ok)
    log(f"{name} checks: {'PASS' if ok else 'FAIL'} {json.dumps(checks, default=str)}; kept per row "
        f"{rec['kept']}; shapes {json.dumps(rec['shapes'])}")
    res["ok"] = res["ok"] and ok
    return dict(name=name, arms=arms, dargs=aargs, rec=rec, state={},
                pairs=[("a12x2", "a6x4"), ("a8x2", "a4x4"), ("a6x4", "a1x4")])


def prepare_site(C: int, a, res: dict) -> dict:
    """Plan 27 phase 1: the B 24 site against the site without its attention at bucket C, compiled and checked."""
    B = 24
    name = f"site24:{C}"
    Pl = dsa.cp_local_pages(C, CP) * dsa.PK_PAGE
    kern = bool(dsa.cp_select_uses_kernel(B, Pl, CP))
    rec = res["cases"].setdefault(name, {"kind": "site24", "C": C, "B": B, "n": N, "Pl": Pl, "compile_s": {},
                                         "kern": kern, "level": int(dsa._fuse_level(None, kern, B, N, Pl))})
    dargs, _ = _inputs(C, B, rec)
    ag = functools.partial(_ag_local, cp=CP)
    rs = functools.partial(_rs_local, cp=CP, rank=RANK)
    arms = {"site": runtime.compile(functools.partial(_site, C=C, cp=CP, ag=ag, rs=rs)),
            "site_noattn": runtime.compile(functools.partial(_site_noattn, C=C, cp=CP, ag=ag, rs=rs))}
    state = {"site_noattn": "noattn"}
    outs = {}
    for arm, fn in arms.items():
        attn_state(state.get(arm, "real"))
        try:
            outs[arm] = _first(fn, dargs, name, arm, rec)
        finally:
            attn_state("real")
    checks = rec["checks"] = {}
    checks["site_finite"] = bool(torch.isfinite(outs["site"].float()).all())
    checks["noattn_finite"] = bool(torch.isfinite(outs["site_noattn"].float()).all())
    checks["site_deterministic"] = bits(arms["site"](*dargs).cpu(), outs["site"])
    checks["noattn_differs"] = not bits(outs["site_noattn"], outs["site"])  # (the attention was taken out)
    ok = all(checks.values())
    rec["checks_ok"] = bool(ok)
    log(f"{name} (level {rec['level']}) checks: {'PASS' if ok else 'FAIL'} {json.dumps(checks)}")
    res["ok"] = res["ok"] and ok
    return dict(name=name, arms=arms, dargs=dargs, rec=rec, state=state, pairs=[("site", "site_noattn")])


def _ndiff(a, b) -> int | None:
    """Elements whose bytes differ (None when the shapes / dtypes differ)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return None
    es = a.element_size()
    va, vb = a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    return int((va.view(-1, es) != vb.view(-1, es)).any(1).sum())


def prepare_split(kind: str, C: int, a, res: dict) -> dict:
    """Plan 29 phase 1: the site arms of `kind` (SPLIT_ARMS) at bucket C on the B-row block's inputs: the served site
    (`dsa.cp_decode`) and a collect run of the mirror first (the givens), then every arm compiled and checked bitwise
    (module docstring)."""
    B = SPLIT_B[kind]
    name = f"{kind}:{C}"
    Pl = dsa.cp_local_pages(C, CP) * dsa.PK_PAGE
    kern = bool(dsa.cp_select_uses_kernel(B, Pl, CP))
    level = int(dsa._fuse_level(None, kern, B, N, Pl))
    chunks = dsa.cp_select_row_chunks(B)
    rec = res["cases"].setdefault(name, {"kind": kind, "C": C, "B": B, "n": N, "Pl": Pl, "compile_s": {}, "kern": kern,
                                         "level": level, "chunks": [list(c) for c in chunks]})
    if level != 2 or not dsa._qk_ok(B, N, Pl):
        raise ValueError(f"{name}: the served site runs level {level} (qk {dsa._qk_ok(B, N, Pl)}), not the level-2 "
                         f"multi-request path (CP_FUSE {dsa.CP_FUSE}, rows {sorted(dsa.CP_FUSE_ROWS)})")
    dargs, _ = _inputs(C, B, rec)
    kw = dict(C=C, cp=CP, ag=functools.partial(_ag_local, cp=CP), rs=functools.partial(_rs_local, cp=CP, rank=RANK))
    attn_state("real")
    o_srv = _first(runtime.compile(functools.partial(_site, **kw)), dargs, name, "served", rec)
    kx = runtime.compile(functools.partial(_arm_Kx, chunks=chunks, **kw))
    t = time.time()
    log(f"{name} collect: compile + first call")
    gx = kx(*dargs)  # (o, sel, keepf, pkc, cand, o_part, st) on the device: the givens
    gxc = tuple(x.cpu() for x in gx)
    rec["compile_s"]["collect"] = round(time.time() - t, 1)
    log(f"{name} collect: done in {rec['compile_s']['collect']} s")
    givens = dict(zip(("o", "sel", "keepf", "pkc", "cand", "o_part", "st"), gx))
    arm_list = SPLIT_ARMS[kind]
    arms = {arm: runtime.compile(functools.partial(ARM_FNS[arm], chunks=KS_CHUNKS if arm == "Ks" else chunks, **kw))
            for arm in arm_list}
    args = {arm: dargs + [givens[k] for k in GIVEN[arm]] for arm in arm_list}
    state = {"N": "noattn_n"}
    outs = {}
    for arm in arm_list:
        attn_state(state.get(arm, "real"))
        try:
            outs[arm] = _first(arms[arm], args[arm], name, arm, rec)
        finally:
            attn_state("real")
    K = outs["K"]
    checks = rec["checks"] = {}
    detail = rec["check_detail"] = {}
    checks["mirror_bitwise_served"] = bits(K[0], o_srv)
    detail["mirror_vs_served_o_ndiff"] = _ndiff(K[0], o_srv)
    checks["collect_bitwise_K"] = all(bits(x, y) for x, y in zip(gxc[:3], K))
    checks["K_finite"] = bool(torch.isfinite(K[0].float()).all())
    for arm in arm_list[1:]:
        o, sl, kf = outs[arm]
        if arm == "N":
            checks["N_sel_keepf_bitwise_K"] = bits(sl, K[1]) and bits(kf, K[2])
            checks["N_o_finite"] = bool(torch.isfinite(o.float()).all())
            checks["N_o_differs"] = not bits(o, K[0])
        else:
            checks[f"{arm}_bitwise_K"] = bits(o, K[0]) and bits(sl, K[1]) and bits(kf, K[2])
            detail[f"{arm}_ndiff"] = [_ndiff(o, K[0]), _ndiff(sl, K[1]), _ndiff(kf, K[2])]
    again = arms["K"](*args["K"])
    checks["K_deterministic"] = all(bits(x.cpu(), y) for x, y in zip(again, K))
    rec["kept"] = [int((K[2][b] > 0).sum()) for b in range(B)]
    rec["selected"] = [int((K[1][b] >= 0).sum()) for b in range(B)]
    rec["shapes"] = {k: [list(v.shape), str(v.dtype)] for k, v in zip(("o", "sel", "keepf", "pkc", "cand", "o_part",
                                                                       "st"), gxc)}
    ok = all(checks.values())
    rec["checks_ok"] = bool(ok)
    log(f"{name} (level {level}, chunks {chunks}) checks: {'PASS' if ok else 'FAIL'} {json.dumps(checks)}; detail "
        f"{json.dumps(detail)}; kept per row {rec['kept']}")
    res["ok"] = res["ok"] and ok
    return dict(name=name, arms=arms, args=args, dargs=dargs, rec=rec, state=state, pairs=SPLIT_PAIRS[kind])


def prepare_kern(C: int, a, res: dict) -> dict:
    """Plan 29 phase 1: the kernel-only regions on the B 24 block's device-precomputed inputs at bucket C: gath24
    (`arena_pk_ctx` alone), sel16 (one 16-row `cp_local_select_qk_tkg` call on the first 4 requests) and cand16
    (`cp_local_select_cand_tkg` on sel16's own scores), compiled and checked."""
    B = 24
    name = f"kern:{C}"
    Pl = dsa.cp_local_pages(C, CP) * dsa.PK_PAGE
    rec = res["cases"].setdefault(name, {"kind": "kern", "C": C, "B": B, "n": N, "Pl": Pl, "compile_s": {}})
    dargs, cpu = _inputs(C, B, rec)
    dev = runtime.device(0)
    pk, base_r = dargs[5], dargs[6]
    gath = runtime.compile(functools.partial(_gath, C=C, cp=CP))
    pkc_c = _first(gath, [pk, base_r], name, "gath24", rec)
    base_c = dsa.cp_split_base(cpu[6], CP)[0]
    ref = dsa.arena_pk_ctx(cpu[5], (torch.div(base_c, dsa.stripe(CP), rounding_mode="floor") * dsa.ARENA_PAGE)
                           .view(B // N, N)[:, 0], Pl)
    checks = rec["checks"] = {}
    checks["gath24_bitwise_cpu"] = bits(pkc_c, ref)
    c16 = [cpu[i][:16].contiguous() for i in (1, 2, 6, 7)]  # q_idx, wts, base_r, start of the first 4 requests
    pkc16_c = pkc_c[:4].contiguous()
    q16, w16, b16, s16 = (t.to(dev) for t in c16)
    pkc16 = pkc16_c.to(dev)
    qk = runtime.compile(functools.partial(_qk_region, cp=CP))
    t = time.time()
    log(f"{name} qk_debug: compile + first call")
    dbg = qk(q16, w16, pkc16, b16, s16)  # (sel, cand, sc, pick) on the device
    sel_d, cand_d, sc_d, pick_d = (x.cpu() for x in dbg)
    rec["compile_s"]["qk_debug"] = round(time.time() - t, 1)
    e_sc = dsa.cp_local_select_qk_ref(c16[0], c16[1], pkc16_c, c16[2], c16[3], CP, debug=1)[2]
    rel = ((sc_d - e_sc).norm(dim=1) / e_sc.norm(dim=1).clamp_min(1e-30)).max().item()
    o_sel, o_cand, o_pick = dsa.cp_local_select_ref(sc_d, c16[2], c16[3], CP, debug=1, cand=1)
    k = dict(scores_rel_max=rel, scores_ok=rel <= SC_REL, sel_exact=bits(sel_d, o_sel), pick_exact=bits(pick_d, o_pick),
             cand_exact=bits(_pz(cand_d), _pz(o_cand)))
    checks["qk_debug_ok"] = k["scores_ok"] and k["sel_exact"] and k["pick_exact"] and k["cand_exact"]
    rec["qk_debug"] = k
    arms = {"gath24": gath, "sel16": runtime.compile(functools.partial(_sel16, cp=CP)),
            "cand16": runtime.compile(functools.partial(_cand16, cp=CP)), "null": runtime.compile(_null)}
    args = {"gath24": [pk, base_r], "sel16": [q16, w16, pkc16, b16, s16], "cand16": [dbg[2], b16, s16],
            "null": [b16]}
    s_sel, s_cand = _first(arms["sel16"], args["sel16"], name, "sel16", rec)
    c_sel, c_cand = _first(arms["cand16"], args["cand16"], name, "cand16", rec)
    nl_ = _first(arms["null"], args["null"], name, "null", rec)
    checks["sel16_bitwise_debug"] = bits(s_sel, sel_d) and bits(s_cand, cand_d)
    checks["cand16_bitwise_sel16"] = bits(c_sel, s_sel) and bits(_pz(c_cand), _pz(s_cand))
    checks["gath24_deterministic"] = bits(gath(pk, base_r).cpu(), pkc_c)
    checks["null_ok"] = bool(torch.equal(nl_, c16[2] + 1))
    ok = all(checks.values())
    rec["checks_ok"] = bool(ok)
    log(f"{name} checks: {'PASS' if ok else 'FAIL'} {json.dumps(checks)}; qk_debug {json.dumps(k)}")
    res["ok"] = res["ok"] and ok
    return dict(name=name, arms=arms, args=args, dargs=None, rec=rec, state={},
                pairs=[("sel16", "cand16"), ("gath24", "null")])


def prepare_gk(C: int, a, res: dict) -> dict:
    """Plan 29 phase 3 (last: the only new device code): the bench-only gather kernel on the B 24 block's arena at
    bucket C: its debug=1 bytes bitwise gath24's pkc, its checksum exact, then timed against gath24."""
    B = 24
    name = f"gk24:{C}"
    Pl = dsa.cp_local_pages(C, CP) * dsa.PK_PAGE
    rec = res["cases"].setdefault(name, {"kind": "gk24", "C": C, "B": B, "n": N, "Pl": Pl, "compile_s": {}})
    dargs, _ = _inputs(C, B, rec)
    pk, base_r = dargs[5], dargs[6]
    _gk_kernel()  # built outside any traced region
    rec["kernel_doc_rev"] = "p29s1.1"
    gath = runtime.compile(functools.partial(_gath, C=C, cp=CP))
    pkc_c = _first(gath, [pk, base_r], name, "gath24", rec)
    got = _first(runtime.compile(functools.partial(_gk_dbg, C=C, cp=CP)), [pk, base_r], name, "gk24_debug", rec)
    checks = rec["checks"] = {}
    checks["gk24_bytes_bitwise_gath24"] = bits(got, pkc_c)
    rec["gk24_bytes_ndiff"] = _ndiff(got, pkc_c)
    gk = runtime.compile(functools.partial(_gk_run, C=C, cp=CP))
    cs = _first(gk, [pk, base_r], name, "gk24", rec)
    checks["gk24_checksum_exact"] = bool(cs.shape == (256, (B // N // 2) * (Pl // 128 // 32))
                                         and torch.equal(cs, gk_checksum(pkc_c, Pl)))
    checks["gk24_deterministic"] = bits(gk(pk, base_r).cpu(), cs)
    null = runtime.compile(_null)
    nl_ = _first(null, [base_r], name, "null", rec)
    checks["null_ok"] = bool(torch.equal(nl_, base_r.cpu() + 1))
    ok = all(checks.values())
    rec["checks_ok"] = bool(ok)
    log(f"{name} checks: {'PASS' if ok else 'FAIL'} {json.dumps(checks)} (bytes ndiff {rec['gk24_bytes_ndiff']})")
    res["ok"] = res["ok"] and ok
    return dict(name=name, arms={"gk24": gk, "gath24": gath, "null": null},
                args={"gk24": [pk, base_r], "gath24": [pk, base_r], "null": [base_r]},
                dargs=None, rec=rec, state={}, pairs=[("gath24", "gk24"), ("gk24", "null")])


def time_case(p: dict, a, res: dict, budget_s: float | None = None) -> None:
    """Phase 2: one case's rounds (its arms in order, reversed on odd rounds: ABBA) behind the pre-window gate, and its
    summary: per arm the medians over counting rounds; per pair (x, y) the median of the rounds' paired x - y. No round
    starts past budget_s (default --time-budget-s) seconds from the start; the rounds are saved as they come."""
    budget = a.time_budget_s if budget_s is None else budget_s
    name, arms, rec = p["name"], p["arms"], p["rec"]
    dargs, args = p.get("dargs"), p.get("args") or {}  # plan 29: per-arm argument lists (else the case's dargs)
    state = p.get("state", {})
    pairs = p.get("pairs") or [(list(arms)[0], arm) for arm in list(arms)[1:]]
    g0 = _graphs()
    order = list(arms)
    rounds = []
    while sum(rd["counts"] for rd in rounds) < a.rounds and len(rounds) < a.max_rounds:
        if time.time() - T0 > budget:
            log(f"{name}: time budget reached after {len(rounds)} rounds")
            break
        r = len(rounds)
        gate = gate_round(a, budget)
        if gate.get("expired"):
            log(f"{name}: time budget reached in the gate after {len(rounds)} rounds")
            break
        rd = {"round": r, "gate": gate, "counts": gate["quiet"], "w": {}}
        for arm in (order if r % 2 == 0 else order[::-1]):
            attn_state(state.get(arm, "real"))
            try:
                s0 = snap()
                ta = time.time()
                tm = runtime.bench(arms[arm], *args.get(arm, dargs), iters=a.iters, warm=a.warm, inflight=4)
                tb = time.time()
                ld = load(s0, snap())
            finally:
                attn_state("real")
            rd["w"][arm] = dict(pipelined_ms=tm.pipelined_ms, latency_ms=tm.latency_ms,
                                p90_latency_ms=tm.p90_latency_ms, iters=tm.iters, load=ld, t=[ta, tb])
        rounds.append(rd)
        rec["rounds"] = rounds
        if SAVE[0] is not None:
            SAVE[0]()
        tag = "counts" if rd["counts"] else "does not count"
        log(f"{name} round {r} ({tag}; pre-window outside {gate['pre']['outside_cores']} cores after "
            f"{gate['waited_s']} s): " + ", ".join(
                f"{arm} {w['pipelined_ms'] * 1e3:.1f} us (sync {w['latency_ms'] * 1e3:.1f}; in-window outside "
                f"{w['load']['outside_cores']})" for arm, w in rd["w"].items()))
    rec["recompiles_during_timing"] = _graphs() - g0 if g0 >= 0 else None
    if SAMPLER[0] is not None and rounds:  # the windows' covering seconds of the 1 s sampler (information)
        time.sleep(1.5)
        for rd in rounds:
            for w in rd["w"].values():
                w["cover"] = rows_load(SAMPLER[0].covering(*w["t"]))
    rec["rounds"] = rounds
    cnt = [rd for rd in rounds if rd["counts"]]
    summ = rec["summary"] = {"counting_rounds": len(cnt), "rounds": len(rounds), "valid": len(cnt) >= a.min_rounds}
    for arm in order:
        ws = [rd["w"][arm] for rd in rounds]
        wc = [rd["w"][arm] for rd in cnt]
        oc = [w["load"]["outside_cores"] for w in ws if w["load"]["outside_cores"] is not None]
        cv = [w["cover"]["outside_cores"] for w in ws if (w.get("cover") or {}).get("outside_cores") is not None]
        summ[arm] = dict(counting=len(wc), of=len(ws), pipelined_us=_med_us(wc, "pipelined_ms"),
                         latency_us=_med_us(wc, "latency_ms"), pipelined_us_all=_med_us(ws, "pipelined_ms"),
                         in_window_outside_median=round(statistics.median(oc), 3) if oc else None,
                         in_window_outside_max=max(oc) if oc else None,
                         covering_outside_median=round(statistics.median(cv), 3) if cv else None,
                         covering_outside_max=max(cv) if cv else None)
    for x, y in pairs:
        d = [1e3 * (rd["w"][x]["pipelined_ms"] - rd["w"][y]["pipelined_ms"]) for rd in cnt]
        dl = [1e3 * (rd["w"][x]["latency_ms"] - rd["w"][y]["latency_ms"]) for rd in cnt]
        da = [1e3 * (rd["w"][x]["pipelined_ms"] - rd["w"][y]["pipelined_ms"]) for rd in rounds]
        summ[f"diff_{x}_minus_{y}"] = dict(
            rounds=len(d), valid=len(d) >= a.min_rounds, pipelined_us=round(statistics.median(d), 1) if d else None,
            pipelined_us_min=round(min(d), 1) if d else None, pipelined_us_max=round(max(d), 1) if d else None,
            latency_us=round(statistics.median(dl), 1) if dl else None,
            all_rounds_pipelined_us=round(statistics.median(da), 1) if da else None, all_rounds=len(da))
    log(f"{name} summary: {json.dumps(summ)}")


def readings(res: dict, min_rounds: int) -> dict:
    """Plan 27's frozen readings from the timed cases: S24 = (5/6) (T(a12x2) - T(a6x4)), S16 = (3/4) (T(a8x2) -
    T(a4x4)), A24 = T(a6x4) (ms; the paired differences' and the arm's medians over counting rounds), the attention
    share per site24 bucket, and the frozen lines' verdict (GO: S24 >= 0.40 and A24 >= 0.45; KILL: S24 < 0.25 or A24 <
    0.30; else BETWEEN; INVALID below min_rounds counting rounds)."""
    out = {}
    for name, rec in res["cases"].items():
        s = rec.get("summary")
        if not s:
            continue
        if rec.get("kind") == "attn":
            d24 = s.get("diff_a12x2_minus_a6x4", {}).get("pipelined_us")
            d16 = s.get("diff_a8x2_minus_a4x4", {}).get("pipelined_us")
            a24 = s.get("a6x4", {}).get("pipelined_us")
            r = dict(case=name, counting_rounds=s["counting_rounds"],
                     S24_ms=None if d24 is None else round(5 / 6 * d24 / 1e3, 4),
                     S16_ms=None if d16 is None else round(3 / 4 * d16 / 1e3, 4),
                     A24_ms=None if a24 is None else round(a24 / 1e3, 4),
                     T_ms={k: (None if s.get(k, {}).get("pipelined_us") is None else
                               round(s[k]["pipelined_us"] / 1e3, 4)) for k in ATTN_FORMS})
            if s["counting_rounds"] < min_rounds or r["S24_ms"] is None or r["A24_ms"] is None:
                r["verdict"] = "INVALID"
            elif r["S24_ms"] < 0.25 or r["A24_ms"] < 0.30:
                r["verdict"] = "KILL"
            elif r["S24_ms"] >= 0.40 and r["A24_ms"] >= 0.45:
                r["verdict"] = "GO"
            else:
                r["verdict"] = "BETWEEN (the lead's call)"
            out.setdefault("attn", []).append(r)
        elif rec.get("kind") == "site24":
            d = s.get("diff_site_minus_site_noattn", {}).get("pipelined_us")
            out.setdefault("site24", []).append(dict(
                case=name, level=rec.get("level"), counting_rounds=s["counting_rounds"],
                site_ms=None if s["site"]["pipelined_us"] is None else round(s["site"]["pipelined_us"] / 1e3, 4),
                site_noattn_ms=(None if s["site_noattn"]["pipelined_us"] is None else
                                round(s["site_noattn"]["pipelined_us"] / 1e3, 4)),
                attention_share_ms=None if d is None else round(d / 1e3, 4)))
    return out


def _ms(us):
    return None if us is None else round(us / 1e3, 4)


SITES_PER_ITER, PIPE_HEDGE = 14, 0.9  # plan 29's conversion: 14 level-2 sites per verify iteration x 0.9 in-pipeline


def readings29(res: dict, min_rounds: int) -> dict:
    """Plan 29's frozen readings (module docstring), validity and verdict from the timed cases (ms; per arm the median
    over counting rounds, per difference the median of the rounds' paired differences)."""
    cs = res["cases"]

    def summ(nm):
        return (cs.get(nm) or {}).get("summary") or {}

    def T(nm, arm):
        return _ms(summ(nm).get(arm, {}).get("pipelined_us"))

    def D(nm, x, y):
        return _ms(summ(nm).get(f"diff_{x}_minus_{y}", {}).get("pipelined_us"))

    s24, s16, kn, gk = "split24:786432", "split16:786432", "kern:786432", "gk24:786432"
    out = {"split": {}}
    for nm in (s24, s16):
        if nm in cs and cs[nm].get("kind") in SPLIT_ARMS:
            out["split"][nm] = dict(counting_rounds=summ(nm).get("counting_rounds"), checks_ok=cs[nm].get("checks_ok"),
                                    gather=D(nm, "K", "P"), select=D(nm, "P", "S"), agmerge=D(nm, "S", "M"),
                                    attention=D(nm, "M", "A"), rest=T(nm, "A"),
                                    attention_prime=D(nm, "K", "N") if nm == s24 else None,
                                    pair=D(nm, "Ks", "K") if nm == s16 else None,
                                    arms={arm: T(nm, arm) for arm in SPLIT_ARMS[cs[nm]["kind"]]})
    gath, pair = D(s24, "K", "P"), D(s16, "Ks", "K")
    cons = None if pair is None else round(pair - CONS_CORR_MS, 4)
    r24 = None if gath is None or cons is None else round(gath + cons, 4)
    sel24, tgk = D(s24, "P", "S"), T(gk, "gk24")
    hide = None if tgk is None or not sel24 else round(tgk / sel24, 3)
    gath16 = D(s16, "K", "P")
    out.update(GATH=gath, PAIR=pair, CONS=cons, R24=r24, HIDE=hide, T_gk24=tgk, select24=sel24)
    gk_net = D(gk, "gk24", "null")
    out["info"] = dict(
        scores_share=D(kn, "sel16", "cand16"), T_sel16=T(kn, "sel16"), T_cand16=T(kn, "cand16"), T_gath24=T(kn, "gath24"),
        T_null=T(kn, "null"), gath24_minus_null=D(kn, "gath24", "null"),
        gath24_minus_gk24=D(gk, "gath24", "gk24"), T_null_gk_case=T(gk, "null"), gk24_minus_null=gk_net,
        HIDE_net_of_floor=None if gk_net is None or not sel24 else round(gk_net / sel24, 3),
        GATH_by_bucket={"524288": D("gp24:524288", "K", "P"), "786432": gath, "1048576": D("gp24:1048576", "K", "P")},
        K_by_bucket={"524288": T("gp24:524288", "K"), "786432": T(s24, "K"), "1048576": T("gp24:1048576", "K")},
        depth_growth_1M_minus_524k=(None if T("gp24:1048576", "K") is None or T("gp24:524288", "K") is None else
                                    round(T("gp24:1048576", "K") - T("gp24:524288", "K"), 4)),
        GATH16=gath16,
        plan_hide_clauses=dict(go_needs_hide_le_0_5=None if hide is None else hide <= 0.5,
                               kill_hide_gt_1_and_cons_lt_0_12=(None if hide is None or cons is None else
                                                                hide > 1.0 and cons < 0.12)),
        # the plan's conversion (EXPECTED GAIN): a 24-row site saves R24 (copy + call pair), a 16-row site GATH16
        # (copy only: it already runs one call pair), x 14 sites x 0.9 per verify iteration
        saving_24row_iter_ms=None if r24 is None else round(r24 * SITES_PER_ITER * PIPE_HEDGE, 3),
        saving_16row_iter_ms=None if gath16 is None else round(gath16 * SITES_PER_ITER * PIPE_HEDGE, 3))
    reasons = []
    k24 = T(s24, "K")
    if k24 is None or not K24_RANGE_MS[0] <= k24 <= K24_RANGE_MS[1]:
        reasons.append(f"K at 24 x 786k = {k24} ms is outside {K24_RANGE_MS}")
    for nm in (s24, s16):
        ck = (cs.get(nm) or {}).get("checks") or {}
        if not ck.get("mirror_bitwise_served"):
            reasons.append(f"{nm}: the mirror is not bitwise dsa.cp_decode")
        bad = [arm for arm in ("P", "S", "M", "A") if ck.get(f"{arm}_bitwise_K") is False]
        if bad or ck.get("collect_bitwise_K") is False:
            reasons.append(f"{nm}: substituted arms not bitwise K: {bad or ['collect']}")
        if (summ(nm).get("counting_rounds") or 0) < min_rounds:
            reasons.append(f"{nm}: {summ(nm).get('counting_rounds')} counting rounds < {min_rounds}")
    premise = dict(Ks_bitwise_K16=((cs.get(s16) or {}).get("checks") or {}).get("Ks_bitwise_K"),
                   gk24_bytes_bitwise_gath24=((cs.get(gk) or {}).get("checks") or {}).get("gk24_bytes_bitwise_gath24"))
    out["premise_bitwise"] = premise
    if reasons:
        out["verdict"] = "INVALID: " + "; ".join(reasons)
    elif False in premise.values():
        out["verdict"] = "KILL (a step-2 bitwise premise failed: " + ", ".join(
            k for k, v in premise.items() if v is False) + ")"
    elif r24 is None:
        out["verdict"] = "INVALID: R24 not measured"
    elif r24 >= GO_R24_MS:
        out["verdict"] = "GO"
    elif r24 < KILL_R24_MS:
        out["verdict"] = "KILL"
    else:
        out["verdict"] = "BETWEEN (the lead's call)"
    return out


def main() -> int:
    global torch, runtime, dsa, ST, WEIGHTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-kernel", default="", help="the parent's dsa_cp_select_nki.py (the c1 cases' old arm)")
    ap.add_argument("--cases", default="attn:786432,site24:786432,site24:131072",
                    help="kinds b16 / c1 (plan 9 step 1), attn / site24 (plan 27 step 1): kind:C, comma list")
    ap.add_argument("--level1", default="1048576", help="b16 buckets that also run fuse 1 (comma list)")
    ap.add_argument("--qk-debug", default="1048576", help="b16 buckets that check the standalone kernel (comma list)")
    ap.add_argument("--line", type=float, default=1.0, help="the frozen outside-load line, cores")
    ap.add_argument("--rounds", type=int, default=10, help="counting rounds per case")
    ap.add_argument("--max-rounds", type=int, default=16)
    ap.add_argument("--min-rounds", type=int, default=5, help="fewer counting rounds: the case is INVALID")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warm", type=int, default=10)
    ap.add_argument("--compile-budget-s", type=float, default=3300.0, help="phase 1: no further case past it")
    ap.add_argument("--gate-max-wait-s", type=float, default=600.0,
                    help="a round's pre-window gate waits at most this long, then runs it (not counting)")
    ap.add_argument("--time-budget-s", type=float, default=4800.0, help="phase 2: no further round past it")
    ap.add_argument("--stall-s", type=float, default=1800.0)
    ap.add_argument("--not-before", default="",
                    help="plan 29: phase 2 (the timing) starts no earlier than this wall time (HH:MM[:SS] UTC, or epoch s)")
    ap.add_argument("--gk-budget-s", type=float, default=4700.0, help="plan 29: phase 3 (gk24) not started past it")
    ap.add_argument("--gk-end-s", type=float, default=5000.0, help="plan 29: phase 3: no further round past it")
    ap.add_argument("--p40-serial", type=int, default=0,
                    help="plan 40: also compile and time SITEs (the serial emission) at 24 x 786k")
    ap.add_argument("--info-rounds", type=int, default=6,
                    help="plan 40: counting rounds targeted in the information cases (the main case: --rounds)")
    a = ap.parse_args()
    a.level1 = {int(x) for x in a.level1.split(",") if x}
    a.qk_debug = {int(x) for x in a.qk_debug.split(",") if x}
    a.base_kernel = str(Path(a.base_kernel).resolve()) if a.base_kernel else ""
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    LOGF[0] = open(out / "log.txt", "a")
    try:
        allowed = set(os.sched_getaffinity(0))
        if allowed - set(CAP):
            os.sched_setaffinity(0, allowed - set(CAP))
    except OSError:
        pass
    os.chdir(tempfile.mkdtemp(prefix="cpfuse_"))  # neuronx-cc writes its log into the working directory
    threading.Thread(target=_watchdog, args=(a.stall_s,), daemon=True).start()
    SAMPLER[0] = Sampler1s(out / "hostload_1s.tsv")  # plan 29: the job-4 gate's 1 s sampler (off the cap CPUs too)
    SAMPLER[0].start()
    res = {"ok": True, "args": {k: (sorted(v) if isinstance(v, set) else v) for k, v in vars(a).items()},
           "cases": {}, "affinity": sorted(os.sched_getaffinity(0)), "cgroup_cpu_stat": CG, "cwd": os.getcwd()}
    log(f"start: affinity {len(res['affinity'])} cpus (cap excluded), cgroup {CG}, "
        f"cores {os.environ.get('NEURON_RT_VISIBLE_CORES')}")
    if CG is None:
        log("WARNING: no cgroup cpu.stat: the outside load is unknown and no timed window counts")

    def save():
        (out / "result.json").write_text(json.dumps(res, indent=1, default=str))

    SAVE[0] = save

    def probe():
        s0 = snap()
        time.sleep(10.0)
        return load(s0, snap())

    import torch as _torch

    torch = _torch
    from merlin.serving.glm5_flash.neuron import runtime as _rt
    from merlin.serving.glm5_flash.neuron.ops import dsa as _dsa
    from merlin.serving.glm5_flash.service import selftest as _st

    runtime, dsa, ST = _rt, _dsa, _st
    res["env"] = runtime.env_summary()
    res["load_start_probe"] = probe()
    log(f"load at start: {res['load_start_probe']}")
    # builds the fused site's kernels; plan 27: integration C's gate, the P/D decode pool's fused rows (the b16 / c1
    # arms pass their own fuse level)
    dsa.set_cp_fuse(2, rows=((16, N), (24, N)))
    ATTN0.update(cp=dsa._DECODE_LSE_CP_OVERRIDE, lse=dsa._DECODE_LSE_OVERRIDE)
    kold = None
    if a.base_kernel:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        nm = PKG + ".dsa_cp_select_nki_i21_1"
        spec = importlib.util.spec_from_file_location(nm, a.base_kernel)
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = PKG
        sys.modules[nm] = mod
        spec.loader.exec_module(mod)
        assert "i21.1" in mod.cp_local_select_qk_tkg.__doc__, "--base-kernel is not the i21.1 kernel"
        from merlin.serving.glm5_flash.neuron.ops import dsa_cp_select_nki as knew

        assert "i21.2" in knew.cp_local_select_qk_tkg.__doc__
        kold = wrap_nki(nki.jit(mod.cp_local_select_qk_tkg))
    g = torch.Generator().manual_seed(7)
    kvb = (torch.randn(HL, 512, 512, generator=g) * 0.05).to(torch.bfloat16)
    WEIGHTS = {"w_uk": kvb[:, :256].contiguous(), "w_uv": kvb[:, 256:].contiguous()}
    preps, last = [], []
    log("phase 1: compile and checks")
    for case in [c for c in a.cases.split(",") if c]:
        kind, C = case.split(":")
        if kind == "c1" and kold is None:
            log(f"{case}: skipped (no --base-kernel)")
            continue
        if kind == "gk24":  # plan 29: the only new device code, compiled, checked and timed after everything else
            last.append((case, int(C)))
            continue
        if time.time() - T0 > a.compile_budget_s:
            log(f"{case}: skipped (elapsed {time.time() - T0:.0f} s > compile budget {a.compile_budget_s:.0f} s)")
            res["cases"][case] = {"skipped": "compile budget"}
            continue
        try:
            if kind in P40_B:
                preps.append(prepare40(kind, int(C), a, res))
            elif kind in SPLIT_B:
                preps.append(prepare_split(kind, int(C), a, res))
            else:
                prep = {"attn": prepare_attn, "site24": prepare_site, "kern": prepare_kern}.get(kind)
                preps.append(prep(int(C), a, res) if prep else prepare(kind, int(C), a, kold, res))
        except Exception as e:  # noqa: BLE001
            res["ok"] = False
            res["cases"].setdefault(case, {})["error"] = f"{type(e).__name__}: {e}"
            log(f"{case}: ERROR {type(e).__name__}: {e}\n{traceback.format_exc()}")
        save()
    res["phase1_end_s"] = round(time.time() - T0, 1)
    nb = parse_not_before(a.not_before)
    res["not_before"] = nb
    while time.time() < nb:  # plan 29: the timed part starts in the lead's quiet window
        log(f"phase 2 waits for --not-before {a.not_before} ({nb - time.time():.0f} s left)")
        time.sleep(min(60.0, max(0.5, nb - time.time())))
    log(f"phase 2: timing (pre-window gate: outside <= {a.line} cores over the 1 s sampler's idle seconds, the last "
        f"{GATE_WIN_S:g} s, waits <= {a.gate_max_wait_s:.0f} s; {a.rounds} counting rounds per case, at most "
        f"{a.max_rounds})")
    res["phase2_start_utc"] = time.strftime("%H:%M:%S", time.gmtime())
    p40_names = [c for c in a.cases.split(",") if c.split(":")[0] in P40_B]
    if p40_names:  # plan 40: BITWISE FIRST, frozen: any difference at 24 x 786k / 24 x 131k is a KILL before timing
        bad = [nm for nm in P40_BITWISE if nm in p40_names and not _p40_bitwise_ok(res["cases"].get(nm) or {})]
        if bad:
            res["p40_kill_before_timing"] = bad
            log(f"plan 40: BITWISE FIRST failed (or errored) at {bad}: no case is timed")
            preps = [p for p in preps if p["rec"].get("kind") not in P40_B]
    for p in preps:
        try:
            if p["rec"].get("kind") in P40_B:  # plan 40: the main case to --rounds, the information cases fewer
                import copy

                ac = copy.copy(a)
                ac.rounds = a.rounds if p["name"] == P40_MAIN else a.info_rounds
                ac.min_rounds = P40_MIN_ROUNDS
                time_case(p, ac, res)
            else:
                time_case(p, a, res)
        except Exception as e:  # noqa: BLE001
            res["ok"] = False
            p["rec"]["error"] = f"{type(e).__name__}: {e}"
            log(f"{p['name']}: ERROR {type(e).__name__}: {e}\n{traceback.format_exc()}")
        save()
    for case, C in last:  # plan 29 phase 3: gk24
        if time.time() - T0 > a.gk_budget_s:
            log(f"{case}: skipped (elapsed {time.time() - T0:.0f} s > --gk-budget-s {a.gk_budget_s:.0f} s)")
            res["cases"][case] = {"skipped": "gk budget"}
            continue
        log(f"phase 3: {case} (the bench-only gather kernel) compile, checks and timing")
        p = None
        try:
            p = prepare_gk(C, a, res)
            save()
            time_case(p, a, res, budget_s=a.gk_end_s)
        except Exception as e:  # noqa: BLE001
            res["ok"] = False
            res["cases"].setdefault(case, {})["error"] = f"{type(e).__name__}: {e}"
            log(f"{case}: ERROR {type(e).__name__}: {e}\n{traceback.format_exc()}")
        save()
    res["load_end_probe"] = probe()
    res["elapsed_s"] = round(time.time() - T0, 1)
    save()
    log("TABLE (pipelined us per call, medians over counting rounds; diff x - y: the median of the rounds' paired "
        f"differences; a round counts when its pre-window outside load is <= {a.line} cores)")
    for case, rec in res["cases"].items():
        s = rec.get("summary")
        if not s:
            log(f"  {case}: {rec.get('error') or rec.get('skipped') or 'not timed'}")
            continue
        arms = [k for k in s if isinstance(s[k], dict) and "counting" in s[k]]
        log(f"  {case} Pl {rec['Pl']} checks {'PASS' if rec.get('checks_ok') else 'FAIL'}, {s['counting_rounds']} of "
            f"{s['rounds']} rounds counting ({'valid' if s['valid'] else 'INVALID'}): "
            + ", ".join(f"{k} {s[k]['pipelined_us']} us" for k in arms) + "; "
            + ", ".join(f"{k[5:]} {v['pipelined_us']} us [{v['pipelined_us_min']}, {v['pipelined_us_max']}] (sync "
                        f"{v['latency_us']})" for k, v in s.items() if k.startswith("diff_")))
    rd = res["readings"] = readings(res, a.min_rounds)
    save()
    for r in rd.get("attn", []):
        log(f"READING {r['case']}: S24 {r['S24_ms']} ms, S16 {r['S16_ms']} ms, A24 {r['A24_ms']} ms; T {r['T_ms']}; "
            f"{r['counting_rounds']} counting rounds")
        log(f"VERDICT {r['verdict']} (GO: S24 >= 0.40 and A24 >= 0.45; KILL: S24 < 0.25 or A24 < 0.30)")
    for r in rd.get("site24", []):
        log(f"READING {r['case']} (level {r['level']}): site {r['site_ms']} ms, site_noattn {r['site_noattn_ms']} ms, "
            f"attention share {r['attention_share_ms']} ms ({r['counting_rounds']} counting rounds)")
    if any(c.get("kind") in P40_B for c in res["cases"].values()):
        r40 = res["readings40"] = readings40(res)
        save()
        for nm, s in r40["cases"].items():
            log(f"READING plan 40 {nm} (ms; {s['counting_rounds']} counting of {s['rounds']} rounds; checks "
                f"{'PASS' if s['checks_ok'] else 'FAIL'}): T {s['T_ms']}; saving per site K - SITE "
                f"{s['saving_per_site_ms']}" + (f"; vs served level 0: {s['saving_vs_served_L0_ms']}" if
                                                s["saving_vs_served_L0_ms"] is not None else "")
                + (f"; serial - pipelined {s['serial_minus_pipe_ms']}" if s["serial_minus_pipe_ms"] is not None
                   else ""))
        log(f"READING plan 40 bitwise first: {json.dumps(r40['bitwise_first'])}")
        log(f"READING plan 40: K24 {r40['K24_ms']} ms (validity {P40_K_RANGE_MS}), SITE24 {r40['SITE24_ms']} ms, "
            f"{r40['counting_rounds']} counting rounds; saving per site {r40['saving_per_site_ms']} ms, per 24-row "
            f"iteration (x {SITES_ITER}) {r40['saving_per_24row_iteration_ms']} ms; 16-row iteration at 786k "
            f"{r40['saving_per_16row_iteration_ms_at_786k']} ms, at 131k vs served level 0 "
            f"{r40['saving_per_16row_iteration_ms_at_131k_vs_served_L0']} ms")
        log(f"VERDICT plan 40 step 1: {r40['verdict']} (frozen: bitwise first; VALIDITY K24 in {P40_K_RANGE_MS} ms and "
            f">= {P40_MIN_ROUNDS} valid rounds; GO SITE24 <= {P40_GO_MS} ms, KILL >= {P40_KILL_MS} ms)")
    if any(c.get("kind") in ("split24", "split16", "gp24", "kern", "gk24") for c in res["cases"].values()):
        r9 = res["readings29"] = readings29(res, a.min_rounds)
        save()
        for nm, s in r9["split"].items():
            log(f"READING {nm} (ms, {s['counting_rounds']} counting rounds, checks "
                f"{'PASS' if s['checks_ok'] else 'FAIL'}): gather {s['gather']}, select {s['select']}, agmerge "
                f"{s['agmerge']}, attention {s['attention']}, rest {s['rest']}"
                + (f", attention' {s['attention_prime']}" if s["attention_prime"] is not None else "")
                + (f", PAIR {s['pair']}" if s["pair"] is not None else "") + f"; arms {s['arms']}")
        log(f"READING plan 29: GATH {r9['GATH']} ms, PAIR {r9['PAIR']} ms, CONS {r9['CONS']} ms (PAIR - "
            f"{CONS_CORR_MS}), R24 {r9['R24']} ms per 24-row site; HIDE {r9['HIDE']} (T(gk24) {r9['T_gk24']} ms / "
            f"select {r9['select24']} ms)")
        log(f"READING plan 29 information: {json.dumps(r9['info'])}")
        log(f"PREMISE (bitwise): {json.dumps(r9['premise_bitwise'])}")
        log(f"VERDICT plan 29 step 1: {r9['verdict']} (frozen: GO if R24 >= {GO_R24_MS} ms per site, KILL if R24 < "
            f"{KILL_R24_MS} ms; INVALID if K at 24 x 786k is outside {K24_RANGE_MS} ms or the mirror is not bitwise "
            f"dsa.cp_decode or a split case has < {a.min_rounds} counting rounds)")
    log(f"END ok={res['ok']} elapsed {res['elapsed_s']} s")
    return 0 if res["ok"] else 3


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(2)
