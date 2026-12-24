"""glm-agentx-uc-c32 plan 12, first step: the P/D hand-off transport on the device (one command job, 48 cores).

Question: does the host-shm hand-off (service/pd_handoff.py, engine.HandoffXfer) move a request's arena pages,
indexer rings and KDA state bitwise from a prefill (P) rank to a decode (D) rank at plan 12's rates, and does it
overlap with prefill-like and decode-like device work? One process per logical core, production pool shapes
(AGENTX_UC_C32: 90 arena pages x 12 layers, 34 KDA layers x 17 slots, the rings of 5 slots) with seeded random
contents; no model weights and no device collective group. The ranks keep in step through a CPU barrier on a torch
TCPStore that the supervisor hosts, with no torch.distributed process group: the lite executor then loads every NEFF as
a 1-rank world (rank 0 of 1), so each rank's NEFFs depend on no other rank, and each rank has its own
NEURON_RT_ROOT_COMM_ID (every NEFF loads collectives: neuron/NOTES.md; j42 failed nrt_load without it).

    vibesys-cli submit command <sha> --image harness --gpus 48 --plan 12 --outputs --timeout 2h --note "..." -- \
        bash -c 'ulimit -c 0 || exit 2; export NEURON_RT_EXEC_TIMEOUT=60; python -m merlin.serving.glm5_flash.bench.pd_xfer_probe'
    (job 4: --gpus 16 and `... pd_xfer_probe --cases c`; plan 31's job 5: --gpus 16 --plan 31 and `--cases t`)

Groups. 8 consecutive cores of the job = one TP8 group of 2 chips. The pairs come from the cores the job was given and
their NUMA nodes (`neuron-ls -j`): S = the 1st and 3rd group of the node holding the most groups (same node), X = that
node's last group not in S and the other node's first group (cross node), T = the remaining two; P = a pair's first
group, D its second, P rank t -> D rank t. On cores 16-63 (G1-G4 on node 0 = chips 4-11, G5-G6 on node 1 = chips
12-15): S = G1 -> G3, X = G4 -> G5, T = G2 -> G6.

Arenas. One memfd per NUMA node, prefaulted by threads pinned to the node (first touch), passed to every rank
(pass_fds); each rank then fills its own page tables for the ranges it uses (MADV_POPULATE_WRITE on its mapping, as a
serving rank would at start), so no copy pays a page fault per 4 KiB. Every extent's place is fixed (`layout`), the
same on every rank.

Requests (this rank's physical pages): tail = 1 page, mean = 8 (j16's mean request, 61 logical pages, on its slowest
rank), r990k = 61 (a 990,016-token request). P's sources: pages [70], [62, 70), [1, 62), request slot 2; D's
destinations: [9], [1, 9), [28, 89), slot 3. Before each import D overwrites its destination with other random bytes
(the same scatter regions, from a poison staging set), so an import that does not write is caught.

Cases.
(a) j6 baseline (glm5-trn2 scripts/h2d_probe.py, ported): today's host-tier spill (r_page_gather + .cpu()) and fill
    (.to(device) + r_page_scatter + wait) at 2 and 4 pages per launch and the KDA snapshot spill / fill, 8 ranks (T's
    P group: (d) reads only its mean pages, still distinct after (a)).
(b) transport: pairs S (extent on its node), X (extent on P's node: X_P, then on D's node: X_D); tail / mean / r990k
    at 1 / 2 / 4 / 8 pages per piece. P exports (each unit: gather launch + wait, then `copy_` of its outputs into the
    record: gather and D2H times apart), then D imports (each piece: H2D into a staging set, then the scatter + wait:
    H2D and scatter times apart; the KDA's H2D apart). 3 repetitions (r990k: 1).
(c) overlap, pair S, ABBA twice: P runs a prefill-like chain (90 regions of 12 chained [2048, 4096] x [4096, 4096]
    bf16 matmuls, lag 4) alone (A) or with one mean-request export per chain in <= 4 ms pieces between region
    launches, reading only outputs a waited region follows (B); D runs a decode-like loop (iterations of 15 launches of
    6 x 16 [32, 4096] x [4096, 4096] matmuls, one iteration in flight) alone (A) or with one import piece (2 pages, or
    the tail) between each iteration's launch and the previous iteration's read (B).
(d) scale: the mean request at 2 pages per piece, each pair alone, then the 3 pairs at once (export window, import
    window), then every P exporting while every D imports.
(e) bitwise: after every run, blake2b of P's source (read through the host tier's own regions: r_page_gather,
    r_kda_gather, the whole rings), of the record and of D's destination, per rank; any difference stops the job (rc
    3). Plus the overwrite-after-H2D check (mean at 2 and 8 pages per piece): each H2D copy's host source is
    overwritten as soon as the copy returns, before its scatter runs (the done counter relies on it); D's bytes must
    still equal P's, and the record must have been overwritten.
Before the cases, every rank runs the new regions on a local round trip at the largest piece (8 pages + rings + KDA)
against the host tier's regions (rc 3 on any difference): the startup self-test.

Outside load: host /proc/stat busy (user + nice + system + steal) minus the job container's cgroup cpu.stat usage, % of
one CPU. Before each timed window every rank idles while rank 0 reads it over the last 2 whole 1 s sampler intervals
(the gate: 10 s waits while > 100%); after the run, the sampler intervals covering the window give its second reading.
FROZEN VALIDITY LINE (job 4, `VALIDITY`): a window is VALID iff both readings are <= 100% of one CPU; (c) is INVALID if
the KDA import fell back to r_kda_scatter or a graph compiled inside a timed (c) window. The window-boundary reading
(jobs 2-3's line; sub-second windows read /proc/stat's 10 ms ticks), the cap CPUs' busy and cs/s are reported only. The
job's processes are pinned off the cap CPUs 25-28,121-124.

Job 4 (`--cases c`, 16 cores): (c) alone on S = G1 -> G2 (one P and one D group per 4-chip block), the KDA import in its
static per-slot form (`HandoffXfer.unpack_kda`), every slot (c) imports into built and run in (c)'s untimed warm-up.

Job 5, plan 31 step 1 (`--cases t`, 16 cores = one 4-chip block: G1 = its first 2 chips, G2 the other 2, so each of
the block's 2 PCIe switches carries one chip of each group: the same-direction worst case): (t) threaded export. Every
rank runs (c)'s prefill-like chain; at each chain boundary (nothing in flight) an exporting rank joins the copy it
handed off at the previous boundary (r7), launches every gather of one wave of a record (the served regions: 2-page
r_page_pack, r_ring_gather, r_kda_pack), waits for the last, hands the outputs to its helper thread and starts the next
chain at once; the helper copy_s them into the rank's memfd slice in record order, PAGES after each page unit and TAIL
last (after the data). The main thread holds every output until it joins the copy. Records (this rank's pages): mean
6 (179 MB with rings and KDA), p90 10 (286 MB), r990k 62 (1.66 GB) in 2 waves, the second at the next boundary. Per
size, after warm-up, ABBA x2 as A T1 T2 T2 T1 A (A: chains alone; T1: G1 exports one record per chain, G2 chains alone;
T2: both export), t_chains chains per phase, one slice per record, each scribbled before its phase and checked after it
(counters, blake2b against the source read through the host tier's regions; rc 3 on a difference); then one untimed
import per size into other pages and slot (the 990k: its own pages, poisoned first) read back the same way. Readings:
r1 helper D2H GB/s per rank, r2 boundary -> TAIL, r3 main-thread boundary time, r4 period (boundary + chain) inflation
T over A per rank, r5 free HBM with a wave's outputs held (allocate until refused), r6 bitwise, r7 join waits; the job
reads its frozen lines (T_LINES) under its validity rule (T_VALIDITY) and gates on the brief's device health (T_HEALTH).

Outputs ($VIBESYS_ARTIFACTS_DIR): pd_xfer_summary.json (tables against the plan's predictions and kill lines),
pd_xfer_rank<NN>.json (every rank's raw timings, digests and windows), pd_xfer_r<NN>.log, pd_xfer_plan.json (groups,
pairs, arenas, placement), pd_xfer_outside.jsonl (1 s host samples), health before / after. rc 0: done; 3: a byte
differs or the self-test failed; 1: a rank failed or the watchdog stopped the ranks.

`--dry`: the same protocol on CPU (12 ranks in groups of 2, small pools, eager regions) for a CPU smoke run of the
script itself; it measures nothing.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pickle
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

MOD = "merlin.serving.glm5_flash.bench.pd_xfer_probe"
ROOT = str(Path(__file__).resolve().parents[4])
T0 = time.time()
CAP = "25-28,121-124"
NEURON_LS = "/opt/aws/neuron/bin/neuron-ls"
ROOT_PORT0, ROOT_PORT_STEP = 61000, 90  # per-rank NEURON_RT_ROOT_COMM_ID ports: 61000 + 90 r (r < 48: <= 65230)
VALIDITY = ("job 4: a timed window is VALID iff (1) its gate sample, the outside load (host /proc/stat user+nice+"
            "system+steal minus the job container's cgroup cpu.stat usage) over the last 2 whole 1 s sampler "
            "intervals taken while every rank sat idle before the window, is <= 100% of one CPU, and (2) the outside "
            "load over the 1 s sampler intervals covering the window is <= 100% of one CPU; NOT_COMPUTABLE if either "
            "is; (c) is INVALID if the KDA import fell back to r_kda_scatter or a graph compiled inside a timed (c) "
            "window; the cap CPUs' busy, cs/s and the window-boundary reading (jobs 2-3's line) are reported only")
T_VALIDITY = ("job 5 (plan 31, the lead's job-4 gate): a timed window is VALID iff its gate sample, the outside load "
              "(host /proc/stat user+nice+system+steal minus the job container's cgroup cpu.stat usage) over the last 2 "
              "whole 1 s sampler intervals taken while every rank sat idle before the window, is <= 100% of one CPU (the "
              "sampler pinned off CPUs 25-28,121-124); NOT_COMPUTABLE if it is; INVALID if any rank compiled a graph in "
              "it; the covering intervals' outside load, the cap CPUs' busy, cs/s and the window-boundary reading are "
              "reported only. A round (A T1 T2 T2 T1 A) is valid iff its 6 windows are; r4 uses valid rounds, r1-r3 and "
              "r7 valid windows; with fewer than 2 valid mean-record rounds the timing lines are not evaluated")
T_LINES = ("frozen 12-21 19:10Z, read on the mean record (r2: median over the arm's exporting ranks of each rank's median "
           "boundary -> TAIL; r4: median over them of each rank's mean period / A's - 1, period = boundary + chain): "
           "PASS iff bitwise everywhere, r2 T1 <= 150 ms, r2 T2 <= 300 ms, r4 T1 <= +1.5%, r4 T2 <= +3%; KILL the "
           "helper-thread copy if r4 T1 > +3% or r2 T1 >= one chain (A's median period); STOP on any byte mismatch")
# the brief's device health since the 12-21 reset (neuron0/3: a stale fabric_error flag, j73-j78 ran on every chip);
# case (t) runs only if every device of the job reads exactly this ((hw_error_event, unhealthy_components); else 1, "")
T_HEALTH = {0: ("5", "fabric_error"), 3: ("5", "fabric_error"), 10: ("2", ""), 14: ("2", ""), 15: ("2", "")}
# j6 (glm5-trn2 h2d_probe, chips 0-1, 8 ranks): GB/s per rank
J6 = {"spill2": (2.90, 3.03), "spill4": (1.41, 1.45), "fill2": (3.31, 4.29), "fill4": (3.39, 4.56),
      "kda_spill": (3.23, 4.11), "kda_fill": (1.07, 1.26)}


@dataclass
class Cfg:
    group: int = 8  # ranks per TP group (2 chips)
    ngroups: int = 6
    pages: int = 90  # arena physical pages per rank (AGENTX_UC_C32)
    slots: int = 5
    kslots: int = 17
    nsnap: int = 9
    ndsa: int = 12  # 11 DSA layers + the MTP layer
    nkda: int = 34
    reqs: dict = field(default_factory=lambda: {"tail": 1, "mean": 8, "r990k": 61})
    p_src: dict = field(default_factory=lambda: {"tail": (70, 71), "mean": (62, 70), "r990k": (1, 62)})
    d_dst: dict = field(default_factory=lambda: {"tail": (9, 10), "mean": (1, 9), "r990k": (28, 89)})
    p_slot: int = 2
    d_slot: int = 3
    self_slot: int = 4
    self_src: tuple = (62, 70)
    self_dst: tuple = (81, 89)
    pieces: tuple = (1, 2, 4, 8)
    reps: dict = field(default_factory=lambda: {"tail": 3, "mean": 3, "r990k": 1})
    arena_gib: float = 24.0
    a_iters: int = 8
    a_pages: tuple = (2, 4)
    pf_k: int = 12  # (c) P: matmuls per prefill-like region
    pf_rows: int = 2048
    dim: int = 4096
    regions: int = 90
    lag: int = 4
    dec_rows: int = 32
    dec_w: int = 16
    dec_r: int = 6
    dec_launch: int = 8  # (c) D: ~70 ms iterations, the plan's decode loop (j44 ran 15 launches = 135 ms)
    skip_iters: int = 2
    phase_s: float = 3.0  # (c): each timed phase, both sides (P stops at the chain crossing it, D at the iteration)
    warm_cap_s: float = 30.0  # (c) warm-up: P chains until every P rank's last two differ < plateau, or this
    plateau: float = 0.01
    quiet_wait_s: float = 1200.0  # step 1b quiet protocol: the most the gates may wait in all (poll every 10 s)
    gate_n: int = 2  # job 4: whole sampler intervals in a gate sample, every rank idle
    sample_s: float = 1.0  # the host sampler's period
    kda_reps: int = 5  # (b) step 1b: repetitions per KDA import form
    budget_s: float = 0.004
    c_pages: int = 2
    rounds: int = 2
    d_reps: int = 3
    stall_s: float = 900.0
    deadline_s: float = 6600.0
    compile_deadline_s: float = 3600.0
    # (t), plan 31 step 1 (module doc): this rank's record pages, sources, import destinations (r990k: its own pages,
    # 62 + 62 > 89), waves per record, pages per gather (pd_xfer.GATHER_PAGES), chains per phase
    t_sizes: tuple = ("mean", "p90", "r990k")
    t_reqs: dict = field(default_factory=lambda: {"mean": 6, "p90": 10, "r990k": 62})
    t_src: dict = field(default_factory=lambda: {"mean": (63, 69), "p90": (69, 79), "r990k": (1, 63)})
    t_dst: dict = field(default_factory=lambda: {"mean": (79, 85), "p90": (79, 89), "r990k": (1, 63)})
    t_waves: dict = field(default_factory=lambda: {"mean": 1, "p90": 1, "r990k": 2})
    t_gather: int = 2
    t_chains: int = 4
    t_rounds: int = 2  # ABBA rounds per size (A T1 T2 T2 T1 A each)
    t_join_s: float = 60.0  # a helper copy not joined by then fails the rank (no silent hang)
    t_phase_s: float = 300.0  # a phase past this dumps every thread's stack and exits the rank
    cases: str = "abcde"
    dry: bool = False
    dry_fallback: bool = False  # --dry only: every static KDA import region refuses to compile (the fallback path)

    @staticmethod
    def dry_cfg() -> "Cfg":
        return Cfg(group=2, pages=14, slots=5, kslots=7, nsnap=3, ndsa=3, nkda=4,
                   reqs={"tail": 1, "mean": 3, "r990k": 5}, p_src={"tail": (9, 10), "mean": (6, 9), "r990k": (1, 6)},
                   d_dst={"tail": (12, 13), "mean": (7, 10), "r990k": (2, 7)}, self_src=(6, 9), self_dst=(10, 13),
                   pieces=(1, 2, 4), reps={"tail": 2, "mean": 2, "r990k": 1}, arena_gib=1.0, a_iters=2,
                   a_pages=(2,), pf_k=2, pf_rows=64, dim=128, regions=12, lag=4, dec_rows=8, dec_w=2, dec_r=2,
                   dec_launch=3, phase_s=0.3, warm_cap_s=2.0, quiet_wait_s=0.0, sample_s=0.2, kda_reps=2, rounds=1,
                   d_reps=1, t_reqs={"mean": 2, "p90": 3, "r990k": 6},
                   t_src={"mean": (7, 9), "p90": (7, 10), "r990k": (1, 7)},
                   t_dst={"mean": (10, 12), "p90": (10, 13), "r990k": (1, 7)},
                   stall_s=600.0, deadline_s=1500.0, compile_deadline_s=600.0, dry=True)

    @property
    def self_n(self) -> int:
        return self.self_src[1] - self.self_src[0]


# ------------------------------------------------------------------------------------------------- host side
def parse_cpulist(s) -> list[int]:
    out: list[int] = []
    for part in str(s or "").replace(" ", "").replace("\n", "").split(","):
        if part:
            a, _, b = part.partition("-")
            out += range(int(a), int(b or a) + 1)
    return out


def visible_cores() -> list[int]:
    """The job's logical cores (NEURON_RT_VISIBLE_CORES, as the CLI gives them), ascending."""
    return sorted(set(parse_cpulist(os.environ.get("NEURON_RT_VISIBLE_CORES", ""))))


def core_table(cores: list[int], cfg: Cfg) -> dict:
    """{core: (device, node)}: `neuron-ls -j` on the device; a fixed 2-node table in --dry."""
    if cfg.dry:
        per = 1
        return {c: (c // per, 0 if i < 4 * cfg.group else 1) for i, c in enumerate(cores)}
    r = subprocess.run([NEURON_LS, "-j"], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise SystemExit(f"neuron-ls -j exited {r.returncode}: {r.stderr.strip()[:300]}")
    out = {}
    for d in json.loads(r.stdout):
        for c in d["neuroncore_ids"]:
            out[int(c)] = (int(d["neuron_device"]), int(d["numa_node"]))
    return out


def plan_groups(cores: list[int], table: dict, cfg: Cfg) -> tuple[list[dict], dict]:
    """Groups of cfg.group consecutive cores (2 whole chips, one node each) and the pairs S / X / T (module doc)."""
    n = cfg.group * cfg.ngroups
    if len(cores) < n:
        raise SystemExit(f"{n} cores needed, NEURON_RT_VISIBLE_CORES gives {len(cores)}: {cores}")
    groups = []
    for i in range(cfg.ngroups):
        cs = cores[i * cfg.group:(i + 1) * cfg.group]
        devs = sorted({table[c][0] for c in cs})
        nodes = sorted({table[c][1] for c in cs})
        per_dev = {d: sum(1 for c in table if table[c][0] == d) for d in devs}
        if len(nodes) != 1 or len(devs) != 2 or any(sum(1 for c in cs if table[c][0] == d) != per_dev[d] for d in devs):
            raise SystemExit(f"group {i + 1} cores {cs}: not 2 whole chips on one node (devices {devs}, nodes {nodes})")
        groups.append(dict(name=f"G{i + 1}", index=i, cores=cs, devices=devs, node=nodes[0]))
    if cfg.ngroups == 2:  # job 4: (c) alone, S = G1 -> G2 (one P and one D group per 4-chip block)
        return groups, {"S": [0, 1]}
    by_node: dict = {}
    for g in groups:
        by_node.setdefault(g["node"], []).append(g["index"])
    main = sorted(by_node, key=lambda k: (-len(by_node[k]), k))[0]
    other = [k for k in sorted(by_node) if k != main]
    if len(by_node[main]) < 3 or not other:
        raise SystemExit(f"groups per node {by_node}: need >= 3 on one node and >= 1 on another")
    s = (by_node[main][0], by_node[main][2])
    x = ([g for g in by_node[main] if g not in s][-1], by_node[other[0]][0])
    rest = [g["index"] for g in groups if g["index"] not in s + x]
    pairs = {"S": list(s), "X": list(x), "T": rest[:2]}
    return groups, pairs


def read_health() -> dict:
    out = {}
    base = Path("/sys/class/neuron_device")
    for d in sorted(base.glob("neuron[0-9]*"), key=lambda p: int(p.name[6:])):
        h = d / "health_status"
        row = {}
        for k in ("unhealthy_components", "hw_error_event"):
            try:
                row[k] = (h / k).read_text().strip()
            except OSError:
                row[k] = None
        out[d.name] = row
    return out


def health_ok(h: dict, devices) -> bool:
    return all(not (h.get(f"neuron{d}", {}).get("unhealthy_components") or "") for d in devices)


def cg_file() -> str | None:
    try:
        with open("/proc/self/cgroup") as f:
            for line in f:
                if line.startswith("0::"):
                    p = line[3:].strip()
                    if ".." in p.split("/"):
                        return None
                    return os.path.join("/sys/fs/cgroup", p.lstrip("/"), "cpu.stat")
    except OSError:
        return None
    return None


class HostLoad:
    """Host / container CPU readings at timed-window boundaries (module doc: outside load)."""

    def __init__(self, cap=CAP):
        self.cap = set(parse_cpulist(cap))
        self.hz = os.sysconf("SC_CLK_TCK")
        self.cg = cg_file()

    def snap(self) -> dict:
        t = time.time()
        host, cap, ctxt = None, {}, None
        with open("/proc/stat") as f:
            for line in f:
                if line.startswith("cpu "):
                    v = [int(x) for x in line.split()[1:9]]
                    host = v + [0] * (8 - len(v))
                elif line.startswith("cpu"):
                    k, *v = line.split()
                    c = int(k[3:])
                    if c in self.cap:
                        v = [int(x) for x in v[:8]]
                        cap[c] = v + [0] * (8 - len(v))
                elif line.startswith("ctxt "):
                    ctxt = int(line.split()[1])
        cg = None
        if self.cg:
            try:
                with open(self.cg) as f:
                    for line in f:
                        if line.startswith("usage_usec "):
                            cg = int(line.split()[1])
            except OSError:
                cg = None
        return dict(t=t, host=host, cap=cap, ctxt=ctxt, cg=cg)

    def window(self, a: dict, b: dict) -> dict:
        def busy(v):
            return v[0] + v[1] + v[2] + v[7]

        dt = b["t"] - a["t"]
        out = dict(t0=round(a["t"], 3), t1=round(b["t"], 3), s=round(dt, 3))
        if dt <= 0 or not a["host"] or not b["host"]:
            return dict(out, mark="NOT_COMPUTABLE", why="no window")
        host = 100.0 * (busy(b["host"]) - busy(a["host"])) / self.hz / dt
        capb = 100.0 * sum(busy(b["cap"][c]) - busy(a["cap"][c]) for c in a["cap"] if c in b["cap"]) / self.hz / dt
        out.update(host_busy_pct=round(host, 1), cap_busy_pct=round(capb, 1),
                   cs_per_s=round((b["ctxt"] - a["ctxt"]) / dt) if a["ctxt"] is not None else None,
                   irq_softirq_pct=round(100.0 * ((b["host"][5] + b["host"][6]) - (a["host"][5] + a["host"][6]))
                                         / self.hz / dt, 1))
        if a["cg"] is None or b["cg"] is None or b["cg"] <= a["cg"]:
            return dict(out, mark="NOT_COMPUTABLE", why="the container's cpu.stat usage unreadable or not growing")
        cont = 100.0 * (b["cg"] - a["cg"]) / 1e6 / dt
        outside = host - cont
        out.update(container_pct=round(cont, 1), outside_pct=round(outside, 1),
                   mark="INVALID" if outside > 100.0 or capb > 100.0 else "ok")
        if dt < 1.0:
            out["short"] = True  # tick-sampled busy: a window under 1 s reads coarse
        return out


def sampler(path: Path, stop: threading.Event, period: float = 1.0) -> None:
    """1 s host samples for the whole run (context: the per-window lines are computed at window boundaries)."""
    hl = HostLoad()
    with open(path, "a") as f:
        while not stop.is_set():
            try:
                f.write(json.dumps(hl.snap()) + "\n")
                f.flush()
            except Exception:  # noqa: BLE001 - a sample lost is reported as a gap
                pass
            stop.wait(period)


def layout(cfg: Cfg, groups: list[dict], geom) -> dict:
    """Fixed extent offsets per node: the self-test slices of the node's ranks (rank order), then one case region
    (every case's extents, reused case after case)."""
    nodes = sorted({g["node"] for g in groups})
    out = {"self": {}, "case_base": {}, "need": {}}
    self_sb = geom.slice_bytes(cfg.self_n)
    for nd in nodes:
        off = 0
        for g in groups:
            if g["node"] != nd:
                continue
            for t in range(cfg.group):
                out["self"][g["index"] * cfg.group + t] = (nd, off)
                off += self_sb
        out["case_base"][nd] = off
    big = cfg.group * geom.slice_bytes(cfg.reqs["r990k"])
    mean = cfg.group * geom.slice_bytes(cfg.reqs["mean"])
    out["mean_ext"] = mean
    out["big_ext"] = big
    for nd in nodes:
        out["need"][nd] = out["case_base"][nd] + max(big, 6 * mean)
    if "t" in cfg.cases:  # (t): one region per rank (its node's case region), a phase's slices of every size fit
        reg, k = max(cfg.t_chains // cfg.t_waves[s] * geom.slice_bytes(cfg.t_reqs[s]) for s in cfg.t_sizes), {}
        out["t"], out["t_region"] = {}, reg
        for g in groups:
            for t in range(cfg.group):
                out["t"][g["index"] * cfg.group + t] = (g["node"], out["case_base"][g["node"]] + k.get(g["node"], 0) * reg)
                k[g["node"]] = k.get(g["node"], 0) + 1
        for nd in nodes:
            out["need"][nd] = max(out["need"][nd], out["case_base"][nd] + k.get(nd, 0) * reg)
    return out


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _tail(p: Path, n: int = 8) -> list[str]:
    try:
        return p.read_text(errors="replace").splitlines()[-n:]
    except OSError:
        return []


def supervise(cfg: Cfg, out: Path) -> int:
    from merlin.serving.glm5_flash.service import pd_handoff as H

    allowed = set(os.sched_getaffinity(0))
    cap = set(parse_cpulist(CAP))
    off_cap = allowed - cap if allowed - cap else allowed
    os.sched_setaffinity(0, off_cap)  # this process, the sampler and every rank (inherited) stay off the cap CPUs
    world = cfg.group * cfg.ngroups
    cores = list(range(world)) if cfg.dry else visible_cores()
    table = core_table(cores, cfg)
    groups, pairs = plan_groups(cores, table, cfg)
    devices = sorted({d for g in groups for d in g["devices"]})
    h0 = {} if cfg.dry else read_health()
    (out / "pd_xfer_health_before.json").write_text(json.dumps(h0, indent=1))
    print(f"[{time.time() - T0:7.1f}s] cores {cores[0]}-{cores[world - 1]}, groups "
          + ", ".join(f"{g['name']}=cores {g['cores'][0]}-{g['cores'][-1]} chips {g['devices']} node {g['node']}"
                      for g in groups)
          + "; pairs " + ", ".join(f"{k}: {groups[v[0]]['name']} -> {groups[v[1]]['name']}" for k, v in pairs.items()),
          flush=True)
    shared = None
    if "t" in cfg.cases:  # (t): the brief's health table, not "clean" (neuron0/3 keep a stale fabric_error flag)
        from merlin.serving.glm5_flash.service.pd_roles import SWITCH_PAIRS

        bad = {d: h0.get(f"neuron{d}") for d in devices if not cfg.dry and (
            (h0.get(f"neuron{d}") or {}).get("hw_error_event"),
            (h0.get(f"neuron{d}") or {}).get("unhealthy_components")) != T_HEALTH.get(d, ("1", ""))}
        if bad:
            print(f"device health before: the job's devices {sorted(bad)} differ from the brief's table: {bad}", flush=True)
            return 1
        shared = [p for p in SWITCH_PAIRS if len(groups) == 2 and len(set(p) & set(groups[0]["devices"])) == 1
                  and len(set(p) & set(groups[1]["devices"])) == 1]
        print(f"[{time.time() - T0:7.1f}s] (t): PCIe switches carrying one chip of each group: {shared} (pd_roles "
              f"SWITCH_PAIRS, j44); health of the job's devices as the brief's table", flush=True)
    elif not cfg.dry and not health_ok(h0, devices):
        print(f"device health before: not clean on the job's devices {devices}: {h0}", flush=True)
        return 1
    geom = H.Geometry.glm(layers=cfg.ndsa, kda_layers=cfg.nkda)
    lay = layout(cfg, groups, geom)
    arenas, place = {}, {}
    for nd in sorted(lay["need"]):
        size = H.align(max(int(cfg.arena_gib * (1 << 30)), lay["need"][nd]))
        a = H.Arena.create(size, f"pd_arena_n{nd}")
        cpus = sorted((set(H.node_cpus(nd)) if not cfg.dry else allowed) & off_cap) or sorted(off_cap)
        r = H.prefault(a, cpus, threads=8)
        place[nd] = dict(bytes=size, prefault=r, numa_pages=H.numa_pages(a), cpus=f"{cpus[0]}..{cpus[-1]} ({len(cpus)})")
        arenas[nd] = a
        print(f"[{time.time() - T0:7.1f}s] arena node {nd}: {size / 2**30:.1f} GiB prefaulted in {r['seconds']} s "
              f"({r['method']}), pages per node {place[nd]['numa_pages']}", flush=True)
    plan = dict(cfg=asdict(cfg), cores=cores, groups=groups, pairs=pairs, layout={
        "self": {str(k): v for k, v in lay["self"].items()}, "case_base": {str(k): v for k, v in lay["case_base"].items()},
        "case_end": {str(k): v for k, v in lay["need"].items()}, "mean_ext": lay["mean_ext"], "big_ext": lay["big_ext"],
        "t": {str(k): v for k, v in lay.get("t", {}).items()}, "t_region": lay.get("t_region")},
        arenas={str(nd): dict(fd=a.fd, size=a.size) for nd, a in arenas.items()}, placement=place,
        validity=T_VALIDITY if "t" in cfg.cases else VALIDITY, geometry=asdict(geom), switches_shared=shared)
    plan_path = out / "pd_xfer_plan.json"
    plan_path.write_text(json.dumps(plan, indent=1, default=list))
    stop = threading.Event()
    th = threading.Thread(target=sampler, args=(out / "pd_xfer_outside.jsonl", stop, cfg.sample_s), daemon=True)
    th.start()
    import datetime

    import torch.distributed as dist

    port = _free_port()
    store = dist.TCPStore("127.0.0.1", port, None, True, datetime.timedelta(seconds=cfg.compile_deadline_s + 600),
                          wait_for_workers=False)  # the ranks' CPU barrier (held until they exit)
    procs, logs = [], []
    for r in range(world):
        env = dict(os.environ)
        # every NEFF loads collectives (neuron/NOTES.md): each rank is a 1-rank world (no process group) with its own
        # root port, outside the ephemeral range and far apart (two groups ~100 apart hung each other at NEFF load)
        env.update(NEURON_RT_NUM_CORES="1", NEURON_RT_VISIBLE_CORES=str(cores[r]), PYTHONUNBUFFERED="1",
                   NEURON_RT_ROOT_COMM_ID=f"127.0.0.1:{ROOT_PORT0 + ROOT_PORT_STEP * r}",
                   PYTHONPATH=os.pathsep.join(filter(None, (ROOT, os.environ.get("PYTHONPATH")))))
        env.setdefault("NEURON_RT_DISABLE_EXECUTION_BARRIER", "1")
        env.setdefault("NEURON_LIBTORCH_COMPILATION_TIMEOUT", "7200")
        env.setdefault("NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS", "256")
        env.setdefault("OMP_NUM_THREADS", "4")
        env.pop("NEURON_RT_ENABLE_DGE_NOTIFICATIONS", None)  # never (device-memory leak)
        wd = tempfile.mkdtemp(prefix=f"pdx_r{r}_")  # neuronx-cc writes its log into the working directory
        lp = out / f"pd_xfer_r{r:02d}.log"
        argv = ([sys.executable, "-m", MOD, "--rank", str(r), "--world", str(world), "--port", str(port),
                 "--plan", str(plan_path), "--out", str(out), "--cases", cfg.cases] + (["--dry"] if cfg.dry else [])
                + (["--dry-fallback"] if cfg.dry_fallback else []))
        with open(lp, "wb") as fh:
            procs.append(subprocess.Popen(argv, env=env, cwd=wd, stdin=subprocess.DEVNULL, stdout=fh,
                                          stderr=subprocess.STDOUT, pass_fds=tuple(a.fd for a in arenas.values())))
        logs.append(lp)
    print(f"[{time.time() - T0:7.1f}s] {world} ranks started (CPU barrier: TCPStore port {port}; NRT root ports "
          f"{ROOT_PORT0}-{ROOT_PORT0 + ROOT_PORT_STEP * (world - 1)} step {ROOT_PORT_STEP})", flush=True)
    t0 = last = time.time()
    sizes, stopped, failed_at = None, None, None
    while any(p.poll() is None for p in procs):
        time.sleep(5)
        s = [lp.stat().st_size if lp.exists() else 0 for lp in logs]
        if s != sizes:
            sizes, last = s, time.time()
        bad = [r for r, p in enumerate(procs) if p.poll() not in (None, 0)]
        if bad and failed_at is None:
            failed_at = time.time()
        if failed_at is not None and time.time() - failed_at > 90:
            stopped = f"rank(s) {bad} exited non-zero"
        elif time.time() - last > cfg.stall_s:
            stopped = f"stall: no rank printed for {cfg.stall_s:.0f} s"
        elif time.time() - t0 > cfg.deadline_s:
            stopped = f"deadline: {cfg.deadline_s:.0f} s"
        if stopped:
            for p in procs:
                if p.poll() is None:
                    p.kill()
            break
    rc = [p.wait() for p in procs]
    stop.set()
    del store
    secs = round(time.time() - t0, 1)
    print(f"[{time.time() - T0:7.1f}s] ranks done in {secs} s, rc {rc}{', STOPPED: ' + stopped if stopped else ''}",
          flush=True)
    for r in sorted(set([0] + [r for r, c in enumerate(rc) if c])):
        print(f"  rank {r} last lines:", *[f"\n    {ln}" for ln in _tail(logs[r])], flush=True)
    h1 = {} if cfg.dry else read_health()
    (out / "pd_xfer_health_after.json").write_text(json.dumps(h1, indent=1))
    changed = {k: (h0.get(k), v) for k, v in h1.items() if h0.get(k) != v}
    try:
        summ = summarize(cfg, plan, out, rc, stopped)
    except Exception:  # noqa: BLE001 - the rank files hold the raw data; the summary is rebuilt from them offline
        import traceback

        traceback.print_exc()
        summ = dict(rc=rc, stopped=stopped, summary_error=traceback.format_exc())
    summ["health"] = dict(before=h0, after=h1, changed=changed)
    (out / "pd_xfer_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print_summary(summ)
    print(f"health changed: {changed or 'no'}", flush=True)
    for a in arenas.values():
        a.close()
    if any(c == 3 for c in rc) or summ.get("bitwise_ok") is False:
        return 3
    return 0 if not stopped and not any(rc) else 1


# ------------------------------------------------------------------------------------------------- summary
def _med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 4) if xs else None


def _rng(xs):
    xs = [x for x in xs if x is not None]
    return [round(min(xs), 4), round(max(xs), 4)] if xs else None


def summarize(cfg: Cfg, plan: dict, out: Path, rc, stopped) -> dict:
    ranks = {}
    for r in range(cfg.group * cfg.ngroups):
        p = out / f"pd_xfer_rank{r:02d}.json"
        try:
            ranks[r] = json.loads(p.read_text())
        except (OSError, ValueError):
            ranks[r] = None
    s: dict = dict(rc=rc, stopped=stopped, validity=VALIDITY, pairs=plan["pairs"],
                   groups=[(g["name"], g["cores"][0], g["cores"][-1], g["devices"], g["node"]) for g in plan["groups"]],
                   placement=plan["placement"], missing=[r for r, v in ranks.items() if v is None])
    got = [v for v in ranks.values() if v]
    s["selftest_ok"] = all(v.get("selftest", {}).get("ok") for v in got) if got else None
    s["bitwise_ok"] = all(v.get("bitwise_ok", False) for v in got) if len(got) == len(ranks) else (
        False if any(v.get("bitwise_ok") is False for v in got) else None)
    s["bitwise_runs"] = max((v.get("bitwise_runs", 0) for v in got), default=0)
    s["windows"] = [w for v in got for w in v.get("windows", [])]
    job4_marks(s["windows"], out / "pd_xfer_outside.jsonl")
    s["outside_per_case"] = case_load(out / "pd_xfer_outside.jsonl", (ranks.get(0) or {}).get("case_t") or {})
    s["invalid_windows"] = [f"{w['tag']}:{w['side']}:{w.get('mark')}" for w in s["windows"] if w.get("mark") != "ok"]
    # (a)
    a = {}
    for v in got:
        for k, x in (v.get("a") or {}).items():
            a.setdefault(k, []).append(x)
    s["a"] = {k: dict(median=_med(x), range=_rng(x), j6=J6.get(k),
                      within_10pct=(None if k not in J6 or _med(x) is None
                                    else J6[k][0] * 0.9 <= _med(x) <= J6[k][1] * 1.1)) for k, x in a.items()}
    # (b): per (config, size, n)
    cells: dict = {}
    for v in got:
        for c in v.get("cells", []):
            if c["tag"].startswith("b/"):
                cells.setdefault((c["cfg"], c["size"], c["n"]), []).append(c)
    b = []
    for (cf, size, n), cs in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        b.append(dict(cfg=cf, size=size, n=n, **cell_table(cs, cfg)))
    s["b"] = b
    s["c"] = c_table([v.get("c") for v in got if v.get("c")])
    d_cells: dict = {}
    for v in got:
        for c in v.get("cells", []):
            if c["tag"].startswith("d"):
                d_cells.setdefault((c["tag"].split("/")[0], c["cfg"]), []).append(c)
    s["d"] = {f"{k[0]}/{k[1]}": cell_table(cs, cfg) for k, cs in sorted(d_cells.items())}
    s["e"] = [c for v in got for c in v.get("cells", []) if c["tag"].startswith("e/") and c.get("role") == "D"]
    kd = [v["b_kda"] for v in got if v.get("b_kda")]  # step 1b: ms per KDA import, over S's D ranks x reps
    s["b_kda"] = {f: dict(median_ms=_med(x), range_ms=_rng(x), n=len(x)) for f in ("scatter", "static")
                  if (x := [t for d in kd for t in d.get(f, [])])}
    r0 = ranks.get(0) or {}
    slots: dict = {}
    for v in got:
        slots.setdefault(json.dumps(v.get("kda_static_slots")), []).append(v["rank"])
    s["kda"] = dict(form=sorted({str(v.get("kda_form")) for v in got}), static_slots=slots,
                    fallback={v["rank"]: v["kda_fallback"][:600] for v in got if v.get("kda_fallback")},
                    c_slots=r0.get("c_slots"))
    s["c_compiled_in_window"] = [f"r{v['rank']}:{p['name']}:{p['graphs_compiled']}" for v in got
                                 for p in (v.get("c") or {}).get("phases", [])
                                 if p.get("round", -1) >= 0 and p.get("graphs_compiled")]
    s["quiet"] = dict(gates=r0.get("quiet_gates"), waited=r0.get("quiet_waits"), wait_s=r0.get("quiet_wait_s"))
    s["verdict"] = verdict(s, cfg)
    if "t" in cfg.cases:
        s["t"] = t_summary(cfg, ranks, out, s["bitwise_ok"], rc, stopped)
    return s


def t_marks(wins: list, path: Path) -> None:
    """(t)'s line (T_VALIDITY): the gate sample decides each window; its covering 1 s intervals are reported only."""
    try:
        rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    except (OSError, ValueError):
        rows = []
    for r in rows:
        r["cap"] = {int(k): v for k, v in (r.get("cap") or {}).items()}
    for w in wins:
        a, b = [r for r in rows if r["t"] <= w["t0"]], [r for r in rows if r["t"] >= w["t1"]]
        cov = HostLoad().window(a[-1], b[0]) if a and b else {}
        w["cover"] = {k: cov.get(k) for k in ("s", "outside_pct", "cap_busy_pct", "cs_per_s")}
        w["boundary_mark"], o = w.get("mark"), (w.get("gate") or {}).get("outside_pct")
        w["mark"] = "NOT_COMPUTABLE" if o is None else "ok" if o <= 100.0 else "INVALID"


def t_summary(cfg: Cfg, ranks: dict, out: Path, bitwise_ok, rc=(), stopped=None) -> dict:
    """(t): per size and arm the readings (module doc) over valid windows (r4: valid rounds), then T_LINES' verdict."""
    got = {r: v["t"] for r, v in ranks.items() if v and v.get("t")}
    wins = (got.get(0) or {}).get("windows", [])
    t_marks(wins, out / "pd_xfer_outside.jsonl")
    comp = sorted({p["name"] for v in got.values() for p in v["phases"] if p.get("graphs_compiled")})
    for w in wins:
        w["mark"] = "INVALID" if w["name"] in comp else w["mark"]
    ok = {w["name"]: w["mark"] == "ok" for w in wins}
    G, world = cfg.group, cfg.group * cfg.ngroups
    ms = lambda xs: [1e3 * x for x in xs if x is not None]  # noqa: E731
    mx = lambda xs: round(max(xs), 3) if xs else None  # noqa: E731
    s = dict(validity=T_VALIDITY, lines=T_LINES, compiled_in_window=comp, sizes={},
             windows=[{k: w.get(k) for k in ("name", "s", "mark", "boundary_mark", "gate", "cover")} for w in wins],
             dcheck={r: v.get("dcheck") for r, v in got.items()}, hbm_gib={r: v.get("hbm") for r, v in got.items()},
             slices_checked=sum(v.get("slices", 0) for v in got.values()))
    for size in cfg.t_sizes:
        rw = {rd: [w for w in wins if w["size"] == size and w["round"] == rd] for rd in range(cfg.t_rounds)}
        rds = [rd for rd, ws in rw.items() if ws and all(ok[w["name"]] for w in ws)]

        def phs(r, arm, rounds=None):
            return [p for p in got.get(r, {}).get("phases", []) if p["size"] == size and p["arm"] == arm
                    and p["round"] >= 0 and ok.get(p["name"]) and (rounds is None or p["round"] in rounds)]

        def infl(r, arm, rounds, skip=0):
            a = [c["period_s"] for p in phs(r, "A", rounds) for c in p["chains"][skip:]]
            t = [c["period_s"] for p in phs(r, arm, rounds) for c in p["chains"][skip:]]
            return 100.0 * (statistics.mean(t) / statistics.mean(a) - 1.0) if a and t else None

        z = dict(valid_rounds=rds, A_period_ms=_med([1e3 * statistics.mean(c["period_s"] for p in phs(r, "A", rds)
                                                                         for c in p["chains"])
                                                     for r in got if phs(r, "A", rds)]))
        for arm, who in (("T1", range(G)), ("T2", range(world))):
            who = [r for r in who if r in got]
            ex = [c for r in who for p in phs(r, arm) for c in p["chains"]]
            recs = {r: [x for p in phs(r, arm) for x in p["recs"]] for r in who}
            waves = [w for x in recs.values() for rc in x for w in rc["waves"]]
            lat = [_med(ms([x["latency_s"] for x in recs[r]])) for r in who if recs[r]]
            grp = {}  # the record's group-level latency (the router imports once every slice shows TAIL)
            for r in who:
                for p in phs(r, arm):
                    for x in p["recs"]:
                        grp.setdefault((p["name"], x["k"], r // G), []).append(x["latency_s"])
            per_round = {rd: _med([infl(r, arm, [rd]) for r in who]) for rd in range(cfg.t_rounds)}
            z[arm] = dict(
                r4_inflation_pct=dict(median=_med([infl(r, arm, rds) for r in who]),
                                      range=_rng([infl(r, arm, rds) for r in who]), per_round=per_round,
                                      steady_median=_med([infl(r, arm, rds, 1) for r in who])),
                r2_latency_ms=dict(median=_med(lat), range=_rng(lat),
                                   group_max=dict(median=_med(ms([max(v) for v in grp.values()])),
                                                  max=mx(ms([max(v) for v in grp.values()])))),
                r1_d2h_GBps_rank=dict(median=_med([w["d2h_GBps"] for w in waves]),
                                      range=_rng([w["d2h_GBps"] for w in waves])),
                r3_boundary_ms=dict(median=_med(ms([c["boundary_s"] for c in ex])),
                                    max=mx(ms([c["boundary_s"] for c in ex])),
                                    launch_median=_med(ms([c.get("launch_s") for c in ex])),
                                    gather_wait_median=_med(ms([c.get("gather_wait_s") for c in ex]))),
                r7_join_wait_ms=dict(median=_med(ms([c["join_s"] for c in ex if "join_s" in c])),
                                     max=mx(ms([c["join_s"] for c in ex if "join_s" in c])),
                                     after_window_max=mx(ms([w["join_wait_s"] for w in waves if w.get("after")]))),
                copy_ms=dict(median=_med(ms([w["copy_s"] for w in waves])), max=mx(ms([w["copy_s"] for w in waves])),
                             start_delay_max=mx(ms([w["start_delay_s"] for w in waves])),
                             item_max=mx(ms([w["max_item_s"] for w in waves]))),
                records=sum(len(x) for x in recs.values()), waves=len(waves))
            if arm == "T1":
                z["T1_neighbours_r4_pct"] = _med([infl(r, "T1", rds) for r in range(G, world) if r in got])
            else:
                sk = {}
                for r in who:
                    for p in phs(r, arm):
                        for c in p["chains"]:
                            sk.setdefault((p["name"], c["k"]), []).append(c["wall"])
                z["T2_boundary_skew_ms"] = dict(median=_med(ms([max(v) - min(v) for v in sk.values()])),
                                                max=mx(ms([max(v) - min(v) for v in sk.values()])))
        s["sizes"][size] = z
    m = s["sizes"].get("mean") or {}
    ev = len(m.get("valid_rounds", [])) >= 2
    bit = False if bitwise_ok is False or not all(all(d.values()) for d in s["dcheck"].values() if d) else (
        None if bitwise_ok is None else True)
    failed = [r for r, c in enumerate(rc) if c] + (["stopped: " + stopped] if stopped else [])
    g = lambda arm, k: ((m.get(arm) or {}).get(k) or {}).get("median")  # noqa: E731
    l1, l2, i1, i2, ch = g("T1", "r2_latency_ms"), g("T2", "r2_latency_ms"), g("T1", "r4_inflation_pct"), g(
        "T2", "r4_inflation_pct"), m.get("A_period_ms")
    chk = lambda v, f: None if not ev or v is None else bool(f(v))  # noqa: E731
    v = dict(evaluated=ev, bitwise_everywhere=bit, failed_ranks=failed,
             r2_T1_le_150ms=dict(ms=l1, ok=chk(l1, lambda x: x <= 150.0)),
             r2_T2_le_300ms=dict(ms=l2, ok=chk(l2, lambda x: x <= 300.0)),
             r4_T1_le_1_5pct=dict(pct=i1, ok=chk(i1, lambda x: x <= 1.5)),
             r4_T2_le_3pct=dict(pct=i2, ok=chk(i2, lambda x: x <= 3.0)),
             kill_r4_T1_gt_3pct=chk(i1, lambda x: x > 3.0),
             kill_r2_T1_ge_chain=dict(chain_ms=ch, killed=chk(l1, lambda x: ch is not None and x >= ch)))
    oks = [v[k]["ok"] for k in ("r2_T1_le_150ms", "r2_T2_le_300ms", "r4_T1_le_1_5pct", "r4_T2_le_3pct")]
    v["verdict"] = ("STOP (a byte differs)" if bit is False else "INCOMPLETE (rank failures or results missing)"
                    if bit is None or failed else "NOT EVALUATED (fewer than 2 valid mean-record rounds)"
                    if not ev else "KILL" if v["kill_r4_T1_gt_3pct"] or v["kill_r2_T1_ge_chain"]["killed"]
                    else "PASS" if all(oks) else "FAIL (no kill line crossed)")
    s["verdict"] = v
    return s


def case_load(path: Path, case_t: dict) -> dict:
    """Outside load over each case's span (rank 0's start / end; the ranks run the cases in step), from the
    supervisor's 1 s host samples: the samples at or before the start and at or after the end."""
    try:
        rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    except (OSError, ValueError):
        return {}
    for r in rows:
        r["cap"] = {int(k): v for k, v in (r.get("cap") or {}).items()}
    hl, out = HostLoad(), {}
    for name, (t0, t1) in case_t.items():
        a = [r for r in rows if r["t"] <= t0]
        b = [r for r in rows if r["t"] >= t1]
        if a and b:
            out[name] = hl.window(a[-1], b[0])
    return out


def quiet_idle(path: Path, t_idle: float, n: int) -> dict | None:
    """Job 4's gate sample: the outside load over the last n whole sampler intervals, every sample taken at or after
    t_idle (every rank idle since). None until there are n such intervals."""
    try:
        with open(path, "rb") as f:
            f.seek(max(0, f.seek(0, 2) - 32768))
            rows = [json.loads(x) for x in f.read().split(b"\n")[1:-1]]
    except (OSError, ValueError):
        rows = []
    rows = [r for r in rows if r["t"] >= t_idle]
    if len(rows) < n + 1:
        return None
    for r in rows:
        r["cap"] = {int(k): v for k, v in (r.get("cap") or {}).items()}
    return HostLoad().window(rows[-1 - n], rows[-1])


def job4_marks(windows: list, path: Path) -> None:
    """The job-4 line (VALIDITY) on every window with a gate sample: the gate's outside load and the outside load
    over the sampler intervals covering the window (the sample at or before its start to the one at or after its
    end); the window-boundary reading stays as boundary_mark (reported only)."""
    try:
        rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    except (OSError, ValueError):
        rows = []
    for r in rows:
        r["cap"] = {int(k): v for k, v in (r.get("cap") or {}).items()}
    hl = HostLoad()
    for w in windows:
        g = w.get("gate")
        if g is None:
            continue
        a = [r for r in rows if r["t"] <= w["t0"]]
        b = [r for r in rows if r["t"] >= w["t1"]]
        cov = hl.window(a[-1], b[0]) if a and b else dict(mark="NOT_COMPUTABLE", why="no covering samples")
        w["boundary_mark"] = w.get("mark")
        w["cover"] = {k: cov.get(k) for k in ("t0", "t1", "s", "outside_pct", "cap_busy_pct", "cs_per_s", "mark")}
        vals = (g.get("outside_pct"), cov.get("outside_pct"))
        w["mark"] = "NOT_COMPUTABLE" if None in vals else "ok" if max(vals) <= 100.0 else "INVALID"


def cell_table(cs: list, cfg: Cfg) -> dict:
    """Rates of one cell's runs (every repetition, every rank): per rank GB/s medians and ranges, per chip, request
    times (the slowest rank of each repetition), and the run's bitwise outcome."""
    P = [c for c in cs if c["role"] == "P"]
    D = [c for c in cs if c["role"] == "D"]
    o: dict = {}

    def per_chip(rows, key):
        by = {}
        for c in rows:
            if c.get(key) is not None:
                by.setdefault((c["rep"], c.get("pair"), c["t"] // (cfg.group // 2)), []).append(c[key])
        return [sum(v) for v in by.values()]

    def req_ms(rows):
        by = {}
        for c in rows:
            by.setdefault((c["rep"], c.get("pair")), []).append(c["total_s"] * 1e3)
        return [max(v) for v in by.values()]

    if P:
        o["out_GBps_rank"] = dict(median=_med([c["out_GBps"] for c in P]), range=_rng([c["out_GBps"] for c in P]))
        o["d2h_GBps_rank"] = dict(median=_med([c["d2h_GBps"] for c in P]), range=_rng([c["d2h_GBps"] for c in P]))
        o["out_GBps_chip"] = _med(per_chip(P, "out_GBps"))
        o["d2h_GBps_chip"] = dict(median=_med(per_chip(P, "d2h_GBps")), range=_rng(per_chip(P, "d2h_GBps")))
        o["gather_ms_per_page"] = _med([c["gather_ms_per_page"] for c in P])
        o["kda_d2h_GBps"] = _med([c.get("kda_d2h_GBps") for c in P])
        o["out_request_ms"] = dict(median=_med(req_ms(P)), range=_rng(req_ms(P)))
    if D:
        o["in_GBps_rank"] = dict(median=_med([c["in_GBps"] for c in D]), range=_rng([c["in_GBps"] for c in D]))
        o["h2d_GBps_rank"] = dict(median=_med([c["h2d_GBps"] for c in D]), range=_rng([c["h2d_GBps"] for c in D]))
        o["in_GBps_chip"] = _med(per_chip(D, "in_GBps"))
        o["h2d_GBps_chip"] = _med(per_chip(D, "h2d_GBps"))
        o["scatter_ms_per_page"] = _med([c["scatter_ms_per_page"] for c in D])
        o["kda_h2d_GBps"] = dict(median=_med([c.get("kda_h2d_GBps") for c in D]),
                                 range=_rng([c.get("kda_h2d_GBps") for c in D]))
        o["kda_scatter_ms"] = _med([c.get("kda_scatter_ms") for c in D])
        o["in_request_ms"] = dict(median=_med(req_ms(D)), range=_rng(req_ms(D)))
    o["runs"] = len({(c["rep"], c.get("pair")) for c in cs})
    o["bitwise"] = all(c.get("bitwise", True) for c in cs)
    return o


def c_table(cs: list) -> dict:
    """(c): per side, per rank the mean period of each phase; inflation of B over A per ABBA round and overall."""
    out: dict = {}
    for side, key in (("P", "region_ms"), ("P_steady", "region_ms_steady"), ("D", "iter_ms")):
        rows = [c for c in cs if c.get("role") == side.split("_")[0] and all(key in p for p in c["phases"])]
        if not rows:
            continue
        rounds = sorted({ph["round"] for c in rows for ph in c["phases"] if ph["round"] >= 0})
        per = {}
        for rd in rounds + ["all"]:
            infl, delta, a_ms, b_ms = [], [], [], []
            for c in rows:
                ph = [p for p in c["phases"] if p["round"] >= 0 and (rd == "all" or p["round"] == rd)]
                A = [p[key] for p in ph if p["arm"] == "A"]
                B = [p[key] for p in ph if p["arm"] == "B"]
                if A and B:
                    ma, mb = statistics.mean(A), statistics.mean(B)
                    a_ms.append(ma)
                    b_ms.append(mb)
                    infl.append(100.0 * (mb / ma - 1.0))
                    delta.append(mb - ma)
            per[str(rd)] = dict(A_ms=_med(a_ms), B_ms=_med(b_ms), inflation_pct=dict(median=_med(infl), range=_rng(infl)),
                                delta_ms=dict(median=_med(delta), range=_rng(delta)))
        out[side] = per
        ex = [p.get("xfer") for c in rows for p in c["phases"] if p["arm"] == "B" and p["round"] >= 0 and p.get("xfer")]
        if ex and side in ("P", "D"):
            out[side + "_xfer"] = {k: _med([e.get(k) for e in ex]) for k in ex[0] if isinstance(ex[0][k], (int, float))}
    return out


def verdict(s: dict, cfg: Cfg) -> dict:
    """The plan's frozen predictions and kill lines, read off the tables (None: not measured)."""
    v: dict = {}

    def cell(cf, size, n):
        for c in s["b"]:
            if (c["cfg"], c["size"], c["n"]) == (cf, size, n):
                return c
        return None

    S = [c for c in s["b"] if c["cfg"] == "S"]
    outs = [c["out_GBps_rank"]["median"] for c in S if c.get("out_GBps_rank") and c["size"] != "tail"]
    ins = [c["in_GBps_rank"]["median"] for c in S if c.get("in_GBps_rank") and c["size"] != "tail"]
    v["b_out_ge_3.0_every_piece"] = dict(min_median=min(outs) if outs else None, ok=min(outs) >= 3.0 if outs else None)
    v["b_in_ge_3.4"] = dict(min_median=min(ins) if ins else None, ok=min(ins) >= 3.4 if ins else None)
    kda = [c["kda_h2d_GBps"]["median"] for c in S if c.get("kda_h2d_GBps")]
    v["b_kda_h2d_ge_3"] = dict(median=_med(kda), ok=_med(kda) >= 3.0 if kda else None)
    for size, lim_o, lim_i in (("mean", 80, 70), ("r990k", 600, 500)):
        o = {n: (cell("S", size, n) or {}).get("out_request_ms", {}).get("median") for n in cfg.pieces}
        i = {n: (cell("S", size, n) or {}).get("in_request_ms", {}).get("median") for n in cfg.pieces}
        v[f"b_{size}_out_le_{lim_o}ms"] = dict(per_piece=o, ok_at=[n for n, x in o.items() if x is not None and x <= lim_o])
        v[f"b_{size}_in_le_{lim_i}ms"] = dict(per_piece=i, ok_at=[n for n, x in i.items() if x is not None and x <= lim_i])
    cross = {}
    for n in cfg.pieces:
        so, xo = cell("S", "mean", n), cell("X_D", "mean", n)
        si, xi = cell("S", "mean", n), cell("X_P", "mean", n)
        if so and xo and so.get("out_GBps_rank") and xo.get("out_GBps_rank"):
            cross[f"out_remote_n{n}_pct_lower"] = round(100 * (1 - xo["out_GBps_rank"]["median"]
                                                             / so["out_GBps_rank"]["median"]), 1)
        if si and xi and si.get("in_GBps_rank") and xi.get("in_GBps_rank"):
            cross[f"in_remote_n{n}_pct_lower"] = round(100 * (1 - xi["in_GBps_rank"]["median"]
                                                            / si["in_GBps_rank"]["median"]), 1)
    v["b_cross_node_12_29pct_lower"] = cross
    d2h_chip = [c["d2h_GBps_chip"]["median"] for c in S if c.get("d2h_GBps_chip") and c["size"] != "tail"]
    v["kill_d2h_below_8GBps_chip"] = dict(min_median=min(d2h_chip) if d2h_chip else None,
                                          killed=min(d2h_chip) < 8.0 if d2h_chip else None)
    c = s.get("c") or {}
    pa = ((c.get("P") or {}).get("all") or {}).get("inflation_pct", {}).get("median")
    da = ((c.get("D") or {}).get("all") or {}).get("inflation_pct", {}).get("median")
    dd = ((c.get("D") or {}).get("all") or {}).get("delta_ms", {}).get("median")
    ps = ((c.get("P_steady") or {}).get("all") or {}).get("inflation_pct", {}).get("median")
    v["c_le_3pct"] = dict(P_pct=pa, D_pct=da, D_delta_ms=dd, P_steady_pct_diagnostic=ps,
                          ok=None if pa is None or da is None else pa <= 3.0 and da <= 3.0 and dd <= 2.0)
    v["kill_c_above_10pct"] = None if pa is None or da is None else (pa > 10.0 or da > 10.0)
    dd_ = s.get("d") or {}
    ratios = {}
    for pair in ("S", "X", "T"):
        one, three, both = dd_.get(f"d0/{pair}"), dd_.get(f"d1/{pair}"), dd_.get(f"d2/{pair}")
        for k, key in (("out", "out_GBps_rank"), ("in", "in_GBps_rank")):
            if one and three and one.get(key) and three.get(key):
                ratios[f"{pair}_{k}_3pairs_time_ratio"] = round(one[key]["median"] / three[key]["median"], 3)
            if one and both and one.get(key) and both.get(key):
                ratios[f"{pair}_{k}_bidir_time_ratio"] = round(one[key]["median"] / both[key]["median"], 3)
    v["d_within_15pct"] = dict(ratios=ratios, ok=all(r <= 1.15 for k, r in ratios.items() if "3pairs" in k)
                               if ratios else None)
    v["e_bitwise_everywhere"] = s.get("bitwise_ok")
    v["c_windows_invalid"] = [t for t in s.get("invalid_windows", []) if t.startswith("c/")]
    v["outside_load_c"] = [dict(tag=w["tag"], side=w["side"], gate_outside_pct=(w.get("gate") or {}).get("outside_pct"),
                                gate_waited=(w.get("gate") or {}).get("waited"),
                                cover_outside_pct=(w.get("cover") or {}).get("outside_pct"),
                                cover_cap_busy_pct=(w.get("cover") or {}).get("cap_busy_pct"),
                                boundary_outside_pct=w.get("outside_pct"), mark=w.get("mark"))
                           for w in s.get("windows", []) if w["tag"].startswith("c/")]
    timed = [w for w in s.get("windows", []) if w["tag"].startswith("c/") and not w["tag"].startswith("c/warm")]
    fb = (s.get("kda") or {}).get("fallback")
    v["c_validity"] = dict(valid=None if not timed else (not fb and not s.get("c_compiled_in_window")
                                                         and all(w.get("mark") == "ok" for w in timed)),
                           windows_not_ok=[f"{w['tag']}:{w['side']}:{w.get('mark')}" for w in timed
                                           if w.get("mark") != "ok"],
                           kda_fallback_ranks=sorted(fb or {}), compiled_in_window=s.get("c_compiled_in_window"))
    return v


def print_summary(s: dict) -> None:
    print("PD_XFER_SUMMARY " + json.dumps(dict(selftest_ok=s.get("selftest_ok"), bitwise_ok=s.get("bitwise_ok"),
                                               bitwise_runs=s.get("bitwise_runs"), missing=s.get("missing"),
                                               invalid_windows=s.get("invalid_windows"))), flush=True)
    print("PD_XFER_A " + json.dumps(s.get("a")), flush=True)
    for c in s.get("b", []):
        print("PD_XFER_B " + json.dumps(c), flush=True)
    print("PD_XFER_C " + json.dumps(s.get("c")), flush=True)
    print("PD_XFER_D " + json.dumps(s.get("d")), flush=True)
    print("PD_XFER_B_KDA " + json.dumps(dict(forms=s.get("b_kda"))), flush=True)
    k = s.get("kda") or {}
    print("PD_XFER_KDA " + json.dumps(k), flush=True)
    if k.get("fallback"):
        print(f"PD_XFER_KDA_FALLBACK the KDA import fell back to r_kda_scatter on ranks {sorted(k['fallback'])}: "
              "(c) INVALID", flush=True)
    print("PD_XFER_QUIET " + json.dumps(s.get("quiet")), flush=True)
    print("PD_XFER_C_VALIDITY " + json.dumps((s.get("verdict") or {}).get("c_validity")), flush=True)
    print("PD_XFER_VERDICT " + json.dumps(s.get("verdict")), flush=True)
    print("PD_XFER_OUTSIDE_PER_CASE " + json.dumps(s.get("outside_per_case")), flush=True)
    t = s.get("t")
    if t:
        for size, z in t["sizes"].items():
            print(f"PD_XFER_T {size} " + json.dumps(z), flush=True)
        print("PD_XFER_T_WINDOWS [name, mark, gate outside %, gate waited, covering outside %] " + json.dumps(
            [[w["name"], w["mark"], (w.get("gate") or {}).get("outside_pct"), (w.get("gate") or {}).get("waited"),
              (w.get("cover") or {}).get("outside_pct")] for w in t["windows"]]), flush=True)
        print("PD_XFER_T_BITWISE " + json.dumps(dict(slices_checked=t["slices_checked"], dcheck=t["dcheck"],
                                                     compiled_in_window=t["compiled_in_window"])), flush=True)
        print("PD_XFER_T_HBM_GIB " + json.dumps(t["hbm_gib"]), flush=True)
        print("PD_XFER_T_VERDICT " + json.dumps(t["verdict"]), flush=True)


# ------------------------------------------------------------------------------------------------- rank side
def r_pf_region(x, w, k: int):
    """(c) P: a prefill-like region, k chained [R, D] x [D, D] matmuls (TensorE-bound)."""
    for _ in range(k):
        x = x @ w
    return x


def r_dec_region(x, ws, r: int):
    """(c) D: a decode-like region, r passes of [32, D] x [D, D] over the weights (HBM-bound)."""
    for _ in range(r):
        for w in ws:
            x = x @ w
    return x


def t_copy(slc, items, clock) -> dict:
    """(t), on the rank's helper thread: the retired gather outputs into the record in record order, a unit's counter
    after its last output (PAGES per page unit, TAIL after the KDA state). It keeps no reference past its return: the
    main thread holds every output and frees it when it joins this copy."""
    t0, nb, mx = clock(), 0, 0.0
    for v, t, c in items:
        a = clock()
        v.copy_(t)
        mx = max(mx, clock() - a)
        nb += v.numel() * v.element_size()
        if c is not None:
            slc.set(*c)
    return dict(t0=t0, t1=clock(), bytes=nb, max_item_s=mx)


def _no_compile(fn):
    """--dry --dry-fallback: a region whose compile fails, as neuronx-cc failed r_kda_unpack at j50."""

    def f(*a):
        from torch._dynamo.exc import BackendCompilerFailed

        raise BackendCompilerFailed(fn, RuntimeError("--dry-fallback: the compile is refused"), None)

    return f


def u8(t):
    import torch

    return memoryview(t.contiguous().view(torch.uint8).numpy())


def b2(*views) -> str:
    h = hashlib.blake2b(digest_size=16)
    for v in views:
        h.update(v)
    return h.hexdigest()


class Rank:
    def __init__(self, a, cfg: Cfg, plan: dict):
        import torch

        from merlin.serving.glm5_flash.neuron import runtime as rt
        from merlin.serving.glm5_flash.neuron.engine import engine as E
        from merlin.serving.glm5_flash.neuron.ops import dsa
        from merlin.serving.glm5_flash.service import pd_handoff as H

        self.torch, self.rt, self.E, self.dsa, self.H = torch, rt, E, dsa, H
        self.cfg, self.plan, self.rank, self.world = cfg, plan, a.rank, a.world
        self.out_dir = Path(a.out)
        self.g, self.t = a.rank // cfg.group, a.rank % cfg.group
        self.grp = plan["groups"][self.g]
        self.node = self.grp["node"]
        self.pairs = {k: tuple(v) for k, v in plan["pairs"].items()}
        self.hl = HostLoad()
        self.res: dict = dict(rank=a.rank, core=os.environ.get("NEURON_RT_VISIBLE_CORES"), group=self.grp["name"],
                              t=self.t, node=self.node, cells=[], windows=[], bitwise_runs=0, bitwise_ok=True,
                              quiet_waits=0, quiet_wait_s=0.0)
        self.dev = torch.device("cpu") if cfg.dry else rt.device(0)
        self.fn: dict = {}
        self.keep: deque = deque(maxlen=512)
        self.store, self.store_timeout, self.nbar, self.ngat, self.nq = a.store, a.store_timeout, 0, 0, 0
        self.arenas = {int(k): H.Arena.attach(v["fd"], v["size"], f"pd_arena_n{k}") for k, v in plan["arenas"].items()}
        self.phase = "init"

    # -------------------------------------------------------------- plumbing
    def log(self, *x):
        print(f"[{time.time() - T0:8.1f}s r{self.rank}]", *x, flush=True)

    def barrier(self):
        """Every rank arrives (CPU only: the supervisor's TCPStore)."""
        self.nbar += 1
        k = f"b{self.nbar}"
        if self.store.add(k, 1) == self.world:
            self.store.set(k + "/go", b"1")
        self.store.wait([k + "/go"], self.store_timeout)

    def gather(self, obj) -> list:
        """Every rank's obj, in rank order (pickled through the store; also a barrier)."""
        self.ngat += 1
        k = f"g{self.ngat}/"
        self.store.set(k + str(self.rank), pickle.dumps(obj))
        keys = [k + str(r) for r in range(self.world)]
        self.store.wait(keys, self.store_timeout)
        return [pickle.loads(v) for v in self.store.multi_get(keys)]

    def compiled(self, name, fn):
        f = self.fn.get(name)
        if f is None:
            if self.cfg.dry_fallback and name.startswith("pd_kda_unpack_s"):
                fn = _no_compile(fn)
            f = self.fn[name] = fn if self.cfg.dry else self.rt.compile(fn)
        return f

    def i32(self, x):
        """A device index tensor, kept referenced for the next 512 (an input must outlive its launch: a freed block
        can take a later H2D copy before a queued region reads it)."""
        t = self.torch.tensor(list(x), dtype=self.torch.int32).to(self.dev)
        self.keep.append(t)
        return t

    def wait(self, out):
        self.rt.wait(out)

    def role(self, pair: tuple) -> str | None:
        return "P" if self.g == pair[0] else "D" if self.g == pair[1] else None

    def leader_of(self, g: int) -> bool:
        return self.rank == g * self.cfg.group

    def snap(self, lead: bool):
        return self.hl.snap() if lead else None

    def quiet(self) -> dict:
        """Job 4's quiet gate (every rank calls it, then idles until it opens): rank 0 reads the outside load over the
        last cfg.gate_n sampler intervals taken since every rank went idle; while it is > 100% of one CPU it waits
        10 s (cfg.quiet_wait_s in all, then the window opens and its gate sample says so). -> the gate sample."""
        self.nq += 1
        k = self.res["quiet_gates"] = f"q{self.nq}"
        self.barrier()
        if self.rank == 0:
            cfg, t_idle, waited = self.cfg, time.time(), False
            while True:
                w = quiet_idle(self.out_dir / "pd_xfer_outside.jsonl", t_idle, cfg.gate_n)
                if w is None:
                    if time.time() - t_idle > 30.0:
                        w = dict(mark="NOT_COMPUTABLE", why="no sampler rows since the ranks went idle")
                        break
                    time.sleep(0.1)
                    continue
                o = w.get("outside_pct")
                if o is None or o <= 100.0 or self.res["quiet_wait_s"] >= cfg.quiet_wait_s:
                    break
                self.res["quiet_waits"] += not waited
                waited = True
                self.log(f"quiet gate {k}: outside {o}% with the job idle, cap {w.get('cap_busy_pct')}%: wait 10 s")
                time.sleep(10.0)
                self.res["quiet_wait_s"] += 10.0
            g = dict(waited=waited, **{x: w.get(x) for x in ("t0", "t1", "outside_pct", "cap_busy_pct", "mark")})
            self.store.set(k, json.dumps(g).encode())
        self.store.wait([k], datetime.timedelta(seconds=self.cfg.quiet_wait_s + 900))
        return json.loads(self.store.get(k))

    def graphs(self) -> int:
        """Graphs dynamo has compiled in this rank so far (a compile inside a timed window shows as a change)."""
        from torch._dynamo.utils import counters

        return int(counters["stats"]["unique_graphs"])

    def start(self, lead: bool):
        """A timed window's first snapshot, behind the quiet gate (every rank calls it)."""
        self.quiet()
        return self.snap(lead)

    def window(self, tag: str, side: str, a, b, extra=None):
        if a is None or b is None:
            return
        w = dict(tag=tag, side=side, **self.hl.window(a, b), **(extra or {}))
        self.res["windows"].append(w)

    def save(self):
        x = getattr(self, "x", None)
        if x is not None:
            self.res.update(kda_form=x.kda_form, kda_fallback=x.kda_fallback, kda_static_slots=x.static_slots())
        (self.out_dir / f"pd_xfer_rank{self.rank:02d}.json").write_text(json.dumps(self.res, indent=1, default=str))

    def fail(self, why: str, code: int = 3):
        self.res["failed"] = why
        self.save()
        self.log("FAIL", why)
        os._exit(code)

    # -------------------------------------------------------------- pools
    def build(self):
        torch, cfg, dsa = self.torch, self.cfg, self.dsa
        gen = torch.Generator().manual_seed(1000 + self.rank)
        P, Q = dsa.ARENA_PAGE, dsa.ARENA_PAGE // dsa.KPOOL

        def up(shape, dt=torch.bfloat16):
            return torch.randn(*shape, generator=gen).to(dt).to(self.dev)

        self.lats = [up((cfg.pages * P, 512)) for _ in range(cfg.ndsa)]
        self.pks = [up((cfg.pages * Q, 128)) for _ in range(cfg.ndsa)]
        self.riks = [up((cfg.slots, dsa.RING, 128)) for _ in range(cfg.ndsa)]
        self.rigs = [up((cfg.slots, dsa.RING, 128)) for _ in range(cfg.ndsa)]
        self.convs = [up((cfg.kslots, 3, 3072)) for _ in range(cfg.nkda)]
        self.ssms = [up((cfg.kslots, 8, 128, 128), torch.float32) for _ in range(cfg.nkda)]
        self.sconv = [torch.zeros(cfg.nsnap, 3, 3072, dtype=torch.bfloat16, device=self.dev) for _ in range(cfg.nkda)]
        self.sssm = [torch.zeros(cfg.nsnap, 8, 128, 128, dtype=torch.float32, device=self.dev) for _ in range(cfg.nkda)]
        maxp = max(max(cfg.pieces), cfg.self_n, cfg.c_pages)
        self.x = self.E.HandoffXfer(self.dev, self.lats, self.pks, self.riks, self.rigs, self.convs, self.ssms,
                                    compile_fn=self.compiled, max_pages=maxp, sets=3)
        self.geom = self.x.geom
        want = self.H.Geometry.glm(layers=cfg.ndsa, kda_layers=cfg.nkda)
        assert self.geom == want, (self.geom, want)
        self.maxp = maxp
        g = self.geom
        pg = torch.Generator().manual_seed(5000 + self.rank)

        def pz(shape, dt=torch.bfloat16):
            return torch.randn(*shape, generator=pg).to(dt).to(self.dev)

        self.poison_pages = [pz((g.page_elems,)) for _ in range(maxp)]
        self.poison_tail = (pz((g.layers, 2, 1, g.ring_n, g.ring_d)), pz((g.kda_layers, 1, *g.conv)),
                            pz((g.kda_layers, 1, *g.ssm), torch.float32))

    def populate(self):
        """This rank's page tables for the arena ranges it uses (its self-test slice, every node's case region): the
        pages exist (the supervisor's prefault); MADV_POPULATE_WRITE on this mapping maps them, once."""
        lay, t0, out = self.plan["layout"], time.time(), {}
        node, off = lay["self"][str(self.rank)]
        r = self.H.prefault(self.arenas[node], (), threads=1, start=off, end=off + self.geom.slice_bytes(self.cfg.self_n))
        out["self"] = r["seconds"]
        if "t" in self.cfg.cases:  # (t): only this rank's own region (no rank touches another's)
            nd, off = lay["t"][str(self.rank)]
            r = self.H.prefault(self.arenas[nd], (), threads=2, start=off, end=off + int(lay["t_region"]))
            out["t"], out["method"] = r["seconds"], r["method"]
        for nd, a in self.arenas.items():
            if "t" in self.cfg.cases and not set(self.cfg.cases) & set("bcde"):
                break
            r = self.H.prefault(a, (), threads=2, start=int(lay["case_base"][str(nd)]), end=int(lay["case_end"][str(nd)]))
            out[f"case_n{nd}"] = r["seconds"]
            out["method"] = r["method"]
        out["s"] = round(time.time() - t0, 2)
        self.res["populate"] = out

    def slice_at(self, node: int, ext_off: int, sb: int):
        return self.H.Slice(self.arenas[node], ext_off + self.t * sb, self.geom)

    # -------------------------------------------------------------- regions (old and synthetic)
    def old(self, name):
        E = self.E
        return self.compiled(name, {"page_gather": E.r_page_gather, "page_scatter": E.r_page_scatter,
                                    "kda_gather": E.r_kda_gather, "kda_scatter": E.r_kda_scatter,
                                    "kda_gather_snap": E.r_kda_gather, "kda_scatter_snap": E.r_kda_scatter}[name])

    def poison(self, pages: list[int], slot: int):
        """D's destination overwritten with other random bytes through the import's own scatters (no H2D)."""
        x, out = self.x, None
        un = x._f("pd_page_unpack", self.E.r_page_unpack)
        for i in range(0, len(pages), self.maxp):
            ch = list(pages[i:i + self.maxp])
            out = un(self.lats, self.pks, self.i32(ch + [0] * (self.maxp - len(ch))), self.poison_pages)
        a = self.i32([slot])
        x._f("pd_ring_scatter", self.E.r_ring_scatter)(self.riks, self.rigs, a, self.poison_tail[0])
        out = x._f("pd_kda_scatter", self.E.r_kda_scatter)(self.convs, self.ssms, a, self.poison_tail[1],
                                                            self.poison_tail[2])
        self.wait(out)

    def dev_digest(self, pages: list[int], slot: int) -> dict:
        """blake2b of this rank's pages / rings / KDA state of `slot` in record order, read through the host tier's
        own regions (independent of the hand-off's)."""
        hp =  hashlib.blake2b(digest_size=16)
        ga = self.old("page_gather")
        for p in pages:
            gl, gp = ga(self.lats, self.pks, self.i32([p]))
            gl, gp = gl.cpu(), gp.cpu()
            for i in range(self.cfg.ndsa):
                hp.update(u8(gl[i]))
                hp.update(u8(gp[i]))
        rk = [r.cpu() for r in self.riks]
        rg = [r.cpu() for r in self.rigs]
        hr = hashlib.blake2b(digest_size=16)
        for i in range(self.cfg.ndsa):
            hr.update(u8(rk[i][slot]))
            hr.update(u8(rg[i][slot]))
        gc, gs = self.old("kda_gather")(self.convs, self.ssms, self.i32([slot]))
        return dict(pages=hp.hexdigest(), rings=hr.hexdigest(), kda=b2(u8(gc.cpu()), u8(gs.cpu())))

    def rec_digest(self, slc, npages: int) -> dict:
        pv, rv, cv, sv = slc.area_bytes(npages)
        return dict(pages=b2(pv), rings=b2(rv), kda=b2(cv, sv))

    # -------------------------------------------------------------- transfers (sequential: rates)
    def export_seq(self, slc, pages, slot, n) -> dict:
        H, now = self.H, time.perf_counter
        exp = H.Exporter(self.x, slc, pages, slot, gather_pages=n, rid=self.rank)
        st = dict(gather_s=0.0, d2h_s=0.0, tail_gather_s=0.0, tail_d2h_s=0.0, kda_d2h_s=0.0, ring_d2h_s=0.0)
        t0 = now()
        while exp.units:
            kind = exp.units[0][0]
            a = now()
            exp.launch()
            self.wait(exp.last_output())
            b = now()
            exp.read()
            c = now()
            if kind == "pages":
                st["gather_s"] += b - a
                st["d2h_s"] += c - b
            else:
                st["tail_gather_s"] += b - a
                st["tail_d2h_s"] += c - b
                st["kda_d2h_s" if kind == "kda" else "ring_d2h_s"] += c - b
        st["total_s"] = now() - t0
        g, npg = self.geom, len(pages)
        pb = npg * g.page_bytes
        st.update(page_bytes=pb, out_GBps=pb / (st["gather_s"] + st["d2h_s"]) / 1e9,
                  d2h_GBps=pb / st["d2h_s"] / 1e9, gather_ms_per_page=1e3 * st["gather_s"] / npg,
                  kda_d2h_GBps=g.kda_bytes / st["kda_d2h_s"] / 1e9 if st["kda_d2h_s"] else None,
                  export_stats=exp.stats)
        return st

    def import_seq(self, slc, pages, slot, n, scribble=None) -> dict:
        H, now = self.H, time.perf_counter
        imp = H.Importer(self.x, slc, pages, slot, max_pages=n)
        st = dict(h2d_s=0.0, scatter_s=0.0, tail_h2d_s=0.0, kda_h2d_s=0.0, ring_h2d_s=0.0, tail_scatter_s=0.0)
        t0 = now()
        k = 0
        while not imp.done:
            r = imp.piece(k, scribble=scribble)
            k += 1
            if r["kind"] is None:
                raise RuntimeError(f"import stalled: imported {imp.imported}/{len(pages)} pages, "
                                   f"committed {slc.get(H.C_PAGES)}, tail {slc.get(H.C_TAIL)}")
            a = now()
            self.wait(r["out"])
            b = now()
            if r["kind"] == "pages":
                st["h2d_s"] += r["h2d_s"]
                st["scatter_s"] += r["launch_s"] + b - a
            else:
                st["tail_h2d_s"] += r["h2d_s"]
                st["kda_h2d_s"] += r["kda_h2d_s"]
                st["ring_h2d_s"] += r["ring_h2d_s"]
                st["tail_scatter_s"] += r["launch_s"] + b - a
        st["total_s"] = now() - t0
        g, npg = self.geom, len(pages)
        pb = npg * g.page_bytes
        st.update(page_bytes=pb, in_GBps=pb / (st["h2d_s"] + st["scatter_s"]) / 1e9, h2d_GBps=pb / st["h2d_s"] / 1e9,
                  scatter_ms_per_page=1e3 * st["scatter_s"] / npg,
                  kda_h2d_GBps=g.kda_bytes / st["kda_h2d_s"] / 1e9 if st["kda_h2d_s"] else None,
                  kda_scatter_ms=1e3 * st["tail_scatter_s"], import_stats=imp.stats)

        return st

    # -------------------------------------------------------------- verification
    def verify(self, tag: str, entries: list, pairs: list, scribble: bool = False) -> bool:
        """Every pair rank t: P's source == the record == D's destination (all three digests). With scribble the
        record read after the import must differ from the source (the overwrite happened)."""
        bad = []
        G = self.cfg.group
        for gp, gd in pairs:
            for t in range(G):
                p, d = entries[gp * G + t], entries[gd * G + t]
                if p is None or d is None or p.get("src") is None or d.get("dst") is None:
                    bad.append((t, "missing"))
                    continue
                if p["src"] != p.get("rec"):
                    bad.append((t, "record != source", p["src"], p.get("rec")))
                if d["dst"] != p["src"]:
                    bad.append((t, "destination != source", p["src"], d["dst"]))
                if scribble and (d.get("rec_after") or {}).get("pages") == p["src"]["pages"]:
                    bad.append((t, "record not overwritten"))
        self.res["bitwise_runs"] += 1
        if bad:
            self.res["bitwise_ok"] = False
            self.log(f"BITWISE MISMATCH {tag}: {bad[:4]}")
        return not bad

    # -------------------------------------------------------------- one transfer run
    def run_seq(self, tag: str, pairs: list, size: str, n: int, rep: int, ext: dict, cfg_name: str,
                scribble: bool = False) -> None:
        """Pairs [(name, gp, gd)] at once: D poisons, P exports (timed window), P digests the record, D imports
        (timed window), D digests its destination; then the bitwise check. ext: pair name -> (node, offset)."""
        cfg = self.cfg
        mine = [(nm, gp, gd) for nm, gp, gd in pairs if self.g in (gp, gd)]
        role = None
        if mine:
            nm, gp, gd = mine[0]
            role = "P" if self.g == gp else "D"
            node, off = ext[nm]
            slc = self.slice_at(node, off, self.geom.slice_bytes(cfg.reqs[size]))
        src, dst = list(range(*cfg.p_src[size])), list(range(*cfg.d_dst[size]))
        if role == "D":
            self.poison(dst, cfg.d_slot)
        self.barrier()
        lead_p = self.leader_of(pairs[0][1])
        lead_d = self.leader_of(pairs[0][2])
        w0 = self.start(lead_p)
        st = None
        if role == "P":
            st = self.export_seq(slc, src, cfg.p_slot, n)
        w1 = self.snap(lead_p)
        self.barrier()
        entry: dict = dict(role=role)
        if role == "P":
            entry.update(src=self.src_digest[size], rec=self.rec_digest(slc, len(src)))
        self.barrier()
        w2 = self.start(lead_d)
        scr = None
        if scribble and role == "D":
            def scr(v):
                v.view(self.torch.uint8).fill_(0xA5)
        if role == "D":
            st = self.import_seq(slc, dst, cfg.d_slot, n, scribble=scr)
        w3 = self.snap(lead_d)
        self.barrier()
        if role == "D":
            entry.update(dst=self.dev_digest(dst, cfg.d_slot))
            if scribble:
                entry["rec_after"] = self.rec_digest(slc, len(dst))
        self.window(tag, "P", w0, w1)
        self.window(tag, "D", w2, w3)
        entries = self.gather(entry)
        ok = self.verify(tag, entries, [(gp, gd) for _, gp, gd in pairs], scribble)
        if role:
            self.res["cells"].append(dict(tag=tag, cfg=cfg_name, pair=mine[0][0], size=size, n=n, rep=rep, role=role,
                                          t=self.t, bitwise=ok, **{k: v for k, v in st.items()}))
        if self.rank in (pairs[0][1] * cfg.group, pairs[0][2] * cfg.group):
            self.log(f"{tag}: " + cell_line(entries_stats(self, tag, role, st)))
        if not ok:
            self.fail(f"bitwise mismatch in {tag}")

    # -------------------------------------------------------------- phases
    def compile_phase(self):
        """Every region the cases run, compiled once (each on one rank, in parallel), then a smoke execution of each on
        every rank that runs it (NEFF cache hits)."""
        cfg = self.cfg
        n_sizes = set()
        for size, npg in cfg.reqs.items():
            for n in cfg.pieces:
                if n <= npg or size == "tail":
                    n = min(n, npg)
                    n_sizes.add(n)
                    if npg % n:
                        n_sizes.add(npg % n)
        n_sizes |= {cfg.self_n, cfg.c_pages, self.maxp}
        self.n_sizes = sorted(n_sizes)
        S = self.pairs["S"]
        tasks = []
        for n in self.n_sizes:
            tasks.append((f"pack{n}", None, lambda n=n: self.x.pack_pages([0] * n)[0]))
            tasks.append((f"unpack{n}", None, lambda n=n: self.x.unpack_pages(0, [0] * n)))
        tasks += [("ring_gather", None, lambda: self.x.pack_rings(0)[0]),
                  ("ring_scatter+kda_scatter", None, lambda: self.x.unpack_tail(0, 0, "scatter")),
                  (f"kda_unpack_s{cfg.self_slot}", None, lambda: self.x.unpack_kda(0, cfg.self_slot, "static")),
                  (f"kda_unpack_s{cfg.d_slot}", None, lambda: self.x.unpack_kda(0, cfg.d_slot, "static")),
                  ("kda_pack", None, lambda: self.x.pack_kda(0)[0]),
                  ("page_gather1", None, lambda: self.old("page_gather")(self.lats, self.pks, self.i32([0]))),
                  ("kda_gather", None, lambda: self.old("kda_gather")(self.convs, self.ssms, self.i32([0])))]
        if "a" in cfg.cases:
            a_group = self.pairs["T"][0]
            for n in cfg.a_pages:
                tasks.append((f"page_gather{n}", a_group,
                              lambda n=n: self.old("page_gather")(self.lats, self.pks, self.i32([0] * n))))
                tasks.append((f"page_scatter{n}", a_group, lambda n=n: self._a_scatter_warm(n)))
            tasks += [("kda_gather_snap", a_group,
                       lambda: self.old("kda_gather_snap")(self.sconv, self.sssm, self.i32([0]))),
                      ("kda_scatter_snap", a_group, lambda: self._a_kda_warm())]
        tasks += [("pf_region", None if "t" in cfg.cases else S[0], lambda: self._pf_warm()),  # (t): every rank
                  ("dec_region", S[1], lambda: self._dec_warm())]
        self.res["compile_tasks"] = [t[0] for t in tasks]
        # 1. compile: task i on one rank (spread over the ranks allowed to run it)
        owners, load = {}, {}
        for i, (name, grp, _) in enumerate(tasks):
            ranks = [r for r in range(self.world) if grp is None or r // cfg.group == grp]
            r = min(ranks, key=lambda r: (load.get(r, 0), (r * 7 + i) % self.world))
            owners[name] = r
            load[r] = load.get(r, 0) + 1
        self.phase = "compile"
        t0 = time.time()
        fails = {}
        for name, grp, fn in tasks:
            if owners[name] == self.rank:
                self.log(f"compile {name} ...")
                a = time.time()
                try:
                    self.wait(fn())
                    self.log(f"compile {name} done in {time.time() - a:.1f} s")
                except Exception as e:  # noqa: BLE001 - every failing region is reported, then the job stops
                    import traceback

                    fails[name] = f"{type(e).__name__}: {e}"[:1500]
                    self.log(f"compile {name} FAILED after {time.time() - a:.1f} s:\n{traceback.format_exc()}")
        bad = {k: v for f in self.gather(fails) for k, v in f.items()}  # (a barrier too)
        self.res["compile_owner"] = {k: v for k, v in owners.items()}
        if bad:
            self.res["compile_failed"] = bad
            if self.rank == 0:
                self.log(f"COMPILE FAILED: {json.dumps(bad)[:4000]}")
            self.fail(f"compile or first launch failed: {sorted(bad)}", code=1)
        self.res["compile_s"] = round(time.time() - t0, 1)
        # 2. smoke: every program this rank runs, once
        self.phase = "smoke"
        t0 = time.time()
        for name, grp, fn in tasks:
            if grp is None or grp == self.g:
                self.wait(fn())
        fb = self.gather(self.x.kda_fallback)  # a static region that failed to compile: the import is r_kda_scatter
        self.res["smoke_s"] = round(time.time() - t0, 1)
        if self.rank == 0:
            bad_fb = {r: f for r, f in enumerate(fb) if f}
            self.log("KDA import: static on every rank" if not bad_fb else
                     f"KDA IMPORT FELL BACK TO r_kda_scatter on ranks {sorted(bad_fb)}, (c) INVALID: "
                     f"{next(iter(bad_fb.values()))[:600]}")
        self.phase = "run"
        self.log(f"compile {self.res['compile_s']} s, smoke {self.res['smoke_s']} s")

    def _a_scatter_warm(self, n):
        P, Q = self.dsa.ARENA_PAGE, self.dsa.ARENA_PAGE // self.dsa.KPOOL
        torch = self.torch
        gl = torch.zeros(self.cfg.ndsa, n * P, 512, dtype=torch.bfloat16).to(self.dev)
        gp = torch.zeros(self.cfg.ndsa, n * Q, 128, dtype=torch.bfloat16).to(self.dev)
        return self.old("page_scatter")(self.lats, self.pks, self.i32([0] * n), gl, gp)

    def _a_kda_warm(self):
        torch = self.torch
        gc = torch.zeros(self.cfg.nkda, 1, 3, 3072, dtype=torch.bfloat16).to(self.dev)
        gs = torch.zeros(self.cfg.nkda, 1, 8, 128, 128, dtype=torch.float32).to(self.dev)
        return self.old("kda_scatter_snap")(self.sconv, self.sssm, self.i32([0]), gc, gs)

    def _chain_weights(self):
        torch, cfg = self.torch, self.cfg
        if getattr(self, "_cw", None) is None:
            gen = torch.Generator().manual_seed(77 + self.rank)
            sc = cfg.dim ** -0.5

            def r(*s, scale=1.0):
                return (torch.randn(*s, generator=gen) * scale).to(torch.bfloat16).to(self.dev)

            self._cw = dict(w=r(cfg.dim, cfg.dim, scale=sc), x=r(cfg.pf_rows, cfg.dim),
                            ws=[r(cfg.dim, cfg.dim, scale=sc) for _ in range(cfg.dec_w)], xd=r(cfg.dec_rows, cfg.dim))
        return self._cw

    def _pf_warm(self):
        cw = self._chain_weights()
        return self.compiled("pf_region", r_pf_region)(cw["x"], cw["w"], self.cfg.pf_k)

    def _dec_warm(self):
        cw = self._chain_weights()
        return self.compiled("dec_region", r_dec_region)(cw["xd"], cw["ws"], self.cfg.dec_r)

    def selftest(self):
        """The new regions at the largest piece on a local round trip (pages self_src -> self_dst, slot p_slot ->
        self_slot) against the host tier's regions; every rank, rc 3 on any difference."""
        cfg = self.cfg
        node, off = self.plan["layout"]["self"][str(self.rank)]
        slc = self.H.Slice(self.arenas[node], off, self.geom)
        src, dst = list(range(*cfg.self_src)), list(range(*cfg.self_dst))
        t0 = time.time()
        a = self.dev_digest(src, cfg.p_slot)
        exp = self.H.Exporter(self.x, slc, src, cfg.p_slot, gather_pages=cfg.self_n)
        exp.finish()
        rec = self.rec_digest(slc, len(src))
        imp = self.H.Importer(self.x, slc, dst, cfg.self_slot, max_pages=cfg.self_n)
        k = 0
        while not imp.done:
            r = imp.piece(k)
            k += 1
            if r["kind"] is None:
                self.fail("self-test import stalled")
            self.wait(r["out"])
        b = self.dev_digest(dst, cfg.self_slot)
        ok = a == rec == b
        for form in ("scatter", "static"):  # both KDA import forms
            ok = ok and self.kda_form(slc, cfg.self_slot, form)[1] == rec["kda"]
        self.res["selftest"] = dict(ok=ok, src=a, record=rec, dst=b, s=round(time.time() - t0, 2), pages=len(src))
        flags = self.gather(ok)
        if not all(flags):
            self.log(f"SELFTEST {'ok' if ok else 'MISMATCH'}: source {a} record {rec} destination {b}")
            self.fail(f"self-test mismatch on ranks {[r for r, f in enumerate(flags) if not f]}")
        self.log(f"self-test ok ({len(src)} pages + rings + KDA, {time.time() - t0:.1f} s)")

    # -------------------------------------------------------------- (a)
    def case_a(self):
        """j6's probe on T's P group: spill / gather-only / fill at a_pages pages per launch, the KDA snapshot."""
        cfg, torch, now = self.cfg, self.torch, time.perf_counter
        gA = self.pairs["T"][0]
        on = self.g == gA
        lead = self.leader_of(gA)
        page_bytes = self.geom.page_bytes
        ga, sc = self.old("page_gather"), self.old("page_scatter")
        res = {}

        def spill(s):
            gl, gp = ga(self.lats, self.pks, self.i32(s))
            return gl.cpu(), gp.cpu()

        def fill(d, hl, hp):
            self.wait(sc(self.lats, self.pks, self.i32(d), hl.to(self.dev), hp.to(self.dev)))

        for n in cfg.a_pages:
            src_sets = [list(range(1 + i * n, 1 + (i + 1) * n)) for i in range(cfg.a_iters)]
            dst_sets = [[45 + p if not cfg.dry else p + cfg.pages // 2 - 1 for p in s] for s in src_sets]
            truth = [spill(s) for s in src_sets] if on else None
            nbytes = n * page_bytes
            self.barrier()
            w0 = self.start(lead)
            t0 = now()
            got = [spill(s) for s in src_sets] if on else None
            t_spill = now() - t0
            w1 = self.snap(lead)
            self.barrier()
            t0 = now()
            if on:
                for s in src_sets:
                    gl, gp = ga(self.lats, self.pks, self.i32(s))
                    self.wait(gl)
            t_gather = now() - t0
            self.barrier()
            w2 = self.start(lead)
            t0 = now()
            if on:
                for d, (hl, hp) in zip(dst_sets, got):
                    fill(d, hl, hp)
            t_fill = now() - t0
            w3 = self.snap(lead)
            self.barrier()
            if on:
                ok_spill = all(torch.equal(a[0].view(torch.int16), b[0].view(torch.int16))
                               and torch.equal(a[1].view(torch.int16), b[1].view(torch.int16))
                               for a, b in zip(got, truth))
                back = [spill(d) for d in dst_sets]
                ok_rt = all(torch.equal(a[0].view(torch.int16), b[0].view(torch.int16))
                            and torch.equal(a[1].view(torch.int16), b[1].view(torch.int16))
                            for a, b in zip(back, truth))
                res[f"spill{n}"] = nbytes * cfg.a_iters / t_spill / 1e9
                res[f"fill{n}"] = nbytes * cfg.a_iters / t_fill / 1e9
                res[f"gather_only_ms{n}"] = 1e3 * t_gather / cfg.a_iters
                res[f"bitwise{n}"] = float(ok_spill and ok_rt)
                if not (ok_spill and ok_rt):
                    self.res["bitwise_ok"] = False
            self.window(f"a/spill{n}", "P", w0, w1)
            self.window(f"a/fill{n}", "P", w2, w3)
        # KDA snapshot entry: slot 3 (random) -> host -> slot 5 -> host (j6)
        g = torch.Generator().manual_seed(9000 + self.rank)
        ks, kg = self.old("kda_scatter_snap"), self.old("kda_gather_snap")
        s3, s5 = (3, 5) if not cfg.dry else (1, 2)
        if on:
            hc = torch.stack([torch.randn(1, 3, 3072, generator=g).to(torch.bfloat16) for _ in range(cfg.nkda)])
            hs = torch.stack([torch.randn(1, 8, 128, 128, generator=g) for _ in range(cfg.nkda)])
            self.wait(ks(self.sconv, self.sssm, self.i32([s3]), hc.to(self.dev), hs.to(self.dev)))
            gk = kg(self.sconv, self.sssm, self.i32([s3]))
            gk = (gk[0].cpu(), gk[1].cpu())
        sbytes = self.geom.kda_bytes
        self.barrier()
        w0 = self.start(lead)
        t0 = now()
        if on:
            for _ in range(cfg.a_iters):
                gk = kg(self.sconv, self.sssm, self.i32([s3]))
                gk = (gk[0].cpu(), gk[1].cpu())
        t_ks = (now() - t0) / cfg.a_iters
        w1 = self.snap(lead)
        self.barrier()
        w2 = self.start(lead)
        t0 = now()
        if on:
            for _ in range(cfg.a_iters):
                self.wait(ks(self.sconv, self.sssm, self.i32([s5]), gk[0].to(self.dev), gk[1].to(self.dev)))
        t_kf = (now() - t0) / cfg.a_iters
        w3 = self.snap(lead)
        self.barrier()
        if on:
            b = kg(self.sconv, self.sssm, self.i32([s5]))
            ok = torch.equal(b[0].cpu().view(torch.int16), hc.view(torch.int16)) and torch.equal(
                b[1].cpu().view(torch.int32), hs.view(torch.int32))
            res.update(kda_spill=sbytes / t_ks / 1e9, kda_fill=sbytes / t_kf / 1e9, kda_bitwise=float(ok))
            if not ok:
                self.res["bitwise_ok"] = False
            self.res["a"] = res
        self.window("a/kda_spill", "P", w0, w1)
        self.window("a/kda_fill", "P", w2, w3)
        flags = self.gather(self.res["bitwise_ok"])
        if lead:
            self.log("a: " + json.dumps({k: round(v, 3) for k, v in res.items()}))
        if not all(flags):
            self.fail("case (a) round trip not bitwise")

    # -------------------------------------------------------------- (b)
    def case_b(self):
        cfg = self.cfg
        base = {int(k): v for k, v in self.plan["layout"]["case_base"].items()}
        S, X = self.pairs["S"], self.pairs["X"]
        node = lambda g: self.plan["groups"][g]["node"]  # noqa: E731
        configs = [("S", S, node(S[0])), ("X_P", X, node(X[0])), ("X_D", X, node(X[1]))]
        for cf, pair, nd in configs:
            for size in ("tail", "mean", "r990k"):
                npg = cfg.reqs[size]
                for n in cfg.pieces:
                    if n > npg and not (size == "tail" and n == cfg.pieces[0]):
                        continue
                    for rep in range(cfg.reps[size]):
                        self.run_seq(f"b/{cf}/{size}/n{n}/r{rep}", [(cf, pair[0], pair[1])], size, n, rep,
                                     {cf: (nd, base[nd])}, cf)
            if cf == "S":
                self.case_b_kda(nd, base[nd])

    def kda_form(self, slc, slot: int, form: str):
        """Step 1b: poison `slot`, stage slc's KDA, time the import in `form` alone. -> (s, the slot's blake2b)."""
        self.poison([], slot)
        _, cb, sb = self.x.staging_tail(0)
        cb.copy_(slc.conv())
        sb.copy_(slc.ssm())
        a = time.perf_counter()
        self.wait(self.x.unpack_kda(0, slot, form))
        t = time.perf_counter() - a
        gc, gs = self.old("kda_gather")(self.convs, self.ssms, self.i32([slot]))
        return t, b2(u8(gc.cpu()), u8(gs.cpu()))

    def case_b_kda(self, nd: int, off: int):
        """(b) step 1b: the KDA import forms on S's D ranks from S's 990k record, each read back bitwise."""
        cfg = self.cfg
        slc = self.slice_at(nd, off, self.geom.slice_bytes(cfg.reqs["r990k"]))
        self.barrier()
        self.quiet()
        if self.role(self.pairs["S"]) == "D":
            _, _, cv, sv = slc.area_bytes(cfg.reqs["r990k"])
            want, out = b2(cv, sv), {}
            for form in ("scatter", "static"):
                out[form] = []
                for _ in range(cfg.kda_reps):
                    t, d = self.kda_form(slc, cfg.d_slot, form)
                    if d != want:
                        self.fail(f"bitwise mismatch in b/kda/{form}: slot {d}, record {want}")
                    out[form].append(round(1e3 * t, 3))
            self.res["b_kda"] = out
            self.log("b/kda ms: " + json.dumps(out))
        self.barrier()

    # -------------------------------------------------------------- (c)
    def case_c(self):
        cfg = self.cfg
        S = self.pairs["S"]
        role = self.role(S)
        nd = self.plan["groups"][S[0]]["node"]
        base = int(self.plan["layout"]["case_base"][str(nd)])
        mext = int(self.plan["layout"]["mean_ext"])
        sb = self.geom.slice_bytes(cfg.reqs["mean"])
        slc1 = self.slice_at(nd, base, sb)  # the committed record D imports
        slc2 = self.slice_at(nd, base + mext, sb)  # P's exports during B
        src, dst = list(range(*cfg.p_src["mean"])), list(range(*cfg.d_dst["mean"]))
        if role == "P":
            e = self.H.Exporter(self.x, slc1, src, cfg.p_slot, gather_pages=cfg.c_pages)
            e.finish()
        self.barrier()
        cw = self._chain_weights() if role else None
        pf = self.compiled("pf_region", r_pf_region)
        dec = self.compiled("dec_region", r_dec_region)
        # step 1b (j44's P chain throttled 6.9 -> ~9 ms/region and cooled at barriers): warm-up to a plateau, matched
        # phase lengths, the same pause before both arms (poison, digests), a re-warm after a quiet-gate wait
        order = [("warm", "A", -1), ("warmB", "B", -1)]
        for rd in range(cfg.rounds):
            order += [(f"A{rd}a", "A", rd), (f"B{rd}a", "B", rd), (f"B{rd}b", "B", rd), (f"A{rd}b", "A", rd)]
        phases = []
        lead_p, lead_d = self.leader_of(S[0]), self.leader_of(S[1])
        run = lambda arm, key, plateau: self._c_run(role, arm, key, plateau, pf, dec, cw, slc1, slc2, src, dst)  # noqa
        # job 4: every slot (c) imports into (Importer(.., cfg.d_slot)) gets its static KDA import region built and run
        # here, untimed and read back bitwise, so no compile lands in a timed window
        c_slots = [cfg.d_slot]
        if role == "D":
            want = self.rec_digest(slc1, len(src))["kda"]
            for slot in c_slots:
                if self.kda_form(slc1, slot, "static")[1] != want:
                    self.fail(f"bitwise mismatch in (c)'s warm KDA import into slot {slot}")
        self.res["c_slots"] = c_slots
        if self.rank == S[1] * cfg.group:
            self.log(f"c: KDA import {self.x.kda_form}, static import regions built for slots {self.x.static_slots()}"
                     + (f"; FALLBACK: {self.x.kda_fallback[:300]}" if self.x.kda_fallback else ""))
        for name, arm, rd in order:
            if role == "D":
                self.poison(dst, cfg.d_slot)
            self.barrier()
            gate = self.quiet()
            for i in range(3):  # a gate that waited (the chains cooled): re-warm, then gate again with the job idle
                if not gate["waited"] or rd < 0:
                    break
                if role:
                    run("A", f"c/rewarm/{name}/{i}", True)
                gate = self.quiet()
            g0 = self.graphs()
            w0 = self.snap(lead_p or lead_d)
            ph = dict(name=name, arm=arm, round=rd)
            if role:
                ph.update(run(arm, f"c/{name}", name == "warm"))
            w1 = self.snap(lead_p or lead_d)
            ph["graphs_compiled"] = self.graphs() - g0
            self.barrier()
            entry = dict(role=role)
            if role == "P":
                entry.update(src=self.src_digest["mean"], rec=self.rec_digest(slc2, len(src)))
            if role == "D":
                entry.update(dst=self.dev_digest(dst, cfg.d_slot))
            if arm == "B":
                ents = self.gather(entry)
                okb = self.verify(f"c/{name}", ents, [S])
                ph["bitwise"] = okb
                if not okb:
                    self.res["c"] = dict(role=role, phases=phases + [ph])
                    self.fail(f"bitwise mismatch in c/{name}")
            if role:
                self.window(f"c/{name}", role, w0, w1, dict(gate=gate))
            phases.append(ph)
            if self.rank in (S[0] * cfg.group, S[1] * cfg.group):
                self.log(f"c/{name}: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                                      for k, v in ph.items() if k not in ("xfer", "chains", "periods")}))
        if role:
            self.res["c"] = dict(role=role, phases=phases)

    def _c_run(self, role, arm, key, plateau, pf, dec, cw, slc1, slc2, src, dst) -> dict:
        """One (c) phase on this side: timed, cfg.phase_s on both sides; warm-up, P chains until every P rank's last
        two differ by < cfg.plateau (or cfg.warm_cap_s), D until the P ranks are done."""
        cfg, now, t0, voted = self.cfg, time.perf_counter, time.perf_counter(), []

        def p_stop(ch):
            if not plateau:
                return len(ch) >= 2 and now() - t0 >= cfg.phase_s
            p = [c["chain_s"] for c in ch]
            if not voted and (len(p) >= 3 and abs(p[-1] / p[-2] - 1) < cfg.plateau or now() - t0 > cfg.warm_cap_s):
                voted.append(self.store.add(key, 1))
            return bool(voted) and self.store.add(key, 0) >= cfg.group

        if role == "P":
            return self._p_phase(arm == "B", p_stop, pf, cw, slc2, src)
        until = (lambda: self.store.add(key, 0) >= cfg.group) if plateau else (lambda: now() - t0 >= cfg.phase_s)
        return self._d_phase(arm == "B", until, dec, cw, slc1, dst)

    def _p_phase(self, export_on, stop, pf, cw, slc, src) -> dict:
        cfg, now = self.cfg, time.perf_counter
        ch = []
        pieces, flush = [], []
        while not ch or not stop(ch):
            exp = self.H.Exporter(self.x, slc, src, cfg.p_slot, gather_pages=cfg.c_pages) if export_on else None
            outs = deque([cw["x"]])
            y = cw["x"]
            done_at = None
            t0 = now()
            for i in range(cfg.regions):
                y = pf(y, cw["w"], cfg.pf_k)
                outs.append(y)  # outs[-1] = region i's output, outs[-2] its input
                if i >= cfg.lag:
                    self.wait(outs[-1 - cfg.lag])  # region i - lag (and every earlier one) has run
                    while len(outs) > cfg.lag + 1:  # region i - lag - 1's output: its reader (i - lag) has run
                        outs.popleft()
                if exp is not None and not exp.done:
                    r = exp.piece(cfg.budget_s, upto=i - cfg.lag - 1, tick=i)
                    pieces.append(r["s"])
                    if r["done"] and done_at is None:
                        done_at = i
            self.wait(y)
            t1 = now()
            f = 0.0
            if exp is not None and not exp.done:
                a = now()
                exp.finish()
                f = now() - a
            flush.append(f)
            ch.append(dict(chain_s=t1 - t0, done_at=done_at, flush_s=f,
                           export=None if exp is None else dict(exp.stats)))
        tot = sum(c["chain_s"] for c in ch)
        out = dict(region_ms=1e3 * tot / (len(ch) * cfg.regions), chains=ch)
        # diagnostic beside the frozen metric: the chains after each phase's first (j44: 7.4 ms cold, then ~9 ms)
        rest = ch[1:] or ch
        out["region_ms_steady"] = 1e3 * sum(c["chain_s"] for c in rest) / (len(rest) * cfg.regions)
        if export_on:
            out["xfer"] = dict(pieces=len(pieces), piece_ms_max=1e3 * max(pieces) if pieces else 0.0,
                               piece_ms_mean=1e3 * statistics.mean(pieces) if pieces else 0.0,
                               flush_ms_max=1e3 * max(flush), done_region_max=max(
                                   (c["done_at"] for c in ch if c["done_at"] is not None), default=None),
                               read_ms_per_chain=1e3 * statistics.mean(c["export"]["read_s"] for c in ch))
        return out

    def _d_phase(self, import_on, until, dec, cw, slc, dst) -> dict:
        cfg, now = self.cfg, time.perf_counter
        imp = None
        periods, h2d, kinds = [], [], []

        held = deque(maxlen=3)  # the intermediates of the iterations not yet read back (and the one before)

        def it(v):
            vs = []
            for _ in range(cfg.dec_launch):
                v = dec(v, cw["ws"], cfg.dec_r)
                vs.append(v)
            held.append(vs)
            return v

        cur = it(cw["xd"])
        t_last = now()
        m = -1
        while m < cfg.skip_iters + 3 or not until():
            m += 1
            nxt = it(cur)
            if import_on:
                if imp is None or imp.done:
                    imp = self.H.Importer(self.x, slc, dst, cfg.d_slot, max_pages=cfg.c_pages)
                r = imp.piece(m)
                kinds.append(r["kind"])
                if r["kind"] is not None:
                    h2d.append(r["h2d_s"])
            self.wait(cur)
            t = now()
            periods.append(t - t_last)
            t_last = t
            cur = nxt
        self.wait(cur)
        if imp is not None:  # complete the import in flight (untimed), then wait for its last scatter
            k = m + 1
            while not imp.done:
                r = imp.piece(k)
                k += 1
                if r["kind"] is None:
                    self.fail("(c) import stalled")
                self.wait(r["out"])
            self.wait(imp.last)
        steady = periods[cfg.skip_iters:] or periods
        out = dict(iter_ms=1e3 * statistics.mean(steady), periods=[round(1e3 * p, 3) for p in periods])
        if import_on:
            out["xfer"] = dict(pieces=sum(1 for k in kinds if k), page_pieces=sum(1 for k in kinds if k == "pages"),
                               tail_pieces=sum(1 for k in kinds if k == "tail"),
                               h2d_ms_mean=1e3 * statistics.mean(h2d) if h2d else 0.0,
                               h2d_ms_max=1e3 * max(h2d) if h2d else 0.0)
        return out

    # -------------------------------------------------------------- (d)
    def case_d(self):
        cfg = self.cfg
        names = ("S", "X", "T")
        base = {int(k): v for k, v in self.plan["layout"]["case_base"].items()}
        mext = int(self.plan["layout"]["mean_ext"])
        ext, ext2 = {}, {}
        k_of = {}
        for i, nm in enumerate(names):
            gp = self.pairs[nm][0]
            nd = self.plan["groups"][gp]["node"]
            k_of[nd] = k_of.get(nd, 0)
            ext[nm] = (nd, base[nd] + k_of[nd] * mext)
            ext2[nm] = (nd, base[nd] + (k_of[nd] + 1) * mext)
            k_of[nd] += 2
        all3 = [(nm, *self.pairs[nm]) for nm in names]
        for rep in range(cfg.d_reps):
            for nm in names:
                self.run_seq(f"d0/{nm}/r{rep}", [(nm, *self.pairs[nm])], "mean", cfg.c_pages, rep, ext, nm)
            self.run_seq(f"d1/all/r{rep}", all3, "mean", cfg.c_pages, rep, ext, "all")
            self.run_both(f"d2/all/r{rep}", all3, rep, ext, ext2)
        # per-pair names of the d1 / d2 cells (the summary groups by pair)
        for c in self.res["cells"]:
            if c["tag"].startswith(("d1/", "d2/")):
                c["cfg"] = c["pair"]

    def run_both(self, tag, pairs, rep, ext, ext2):
        """Every P exports the mean request into ext2 while every D imports the record committed in ext (one window
        for both sides); then both bitwise checks."""
        cfg = self.cfg
        mine = [(nm, gp, gd) for nm, gp, gd in pairs if self.g in (gp, gd)]
        role = None
        if mine:
            nm, gp, gd = mine[0]
            role = "P" if self.g == gp else "D"
            sb = self.geom.slice_bytes(cfg.reqs["mean"])
            slc_in = self.slice_at(ext[nm][0], ext[nm][1], sb)
            slc_out = self.slice_at(ext2[nm][0], ext2[nm][1], sb)
        src, dst = list(range(*cfg.p_src["mean"])), list(range(*cfg.d_dst["mean"]))
        if role == "D":
            self.poison(dst, cfg.d_slot)
        self.barrier()
        lead = self.leader_of(pairs[0][1])
        w0 = self.start(lead)
        st = None
        if role == "P":
            st = self.export_seq(slc_out, src, cfg.p_slot, cfg.c_pages)
        elif role == "D":
            st = self.import_seq(slc_in, dst, cfg.d_slot, cfg.c_pages)
        w1 = self.snap(lead)
        self.barrier()
        entry = dict(role=role)
        if role == "P":
            entry.update(src=self.src_digest["mean"], rec=self.rec_digest(slc_out, len(src)))
        if role == "D":
            entry.update(dst=self.dev_digest(dst, cfg.d_slot))
        self.window(tag, "both", w0, w1)
        ents = self.gather(entry)
        ok = self.verify(tag, ents, [(gp, gd) for _, gp, gd in pairs])
        if role:
            self.res["cells"].append(dict(tag=tag, cfg=mine[0][0], pair=mine[0][0], size="mean", n=cfg.c_pages,
                                          rep=rep, role=role, t=self.t, bitwise=ok, **st))
        if not ok:
            self.fail(f"bitwise mismatch in {tag}")

    # -------------------------------------------------------------- (e)
    def case_e(self):
        cfg = self.cfg
        S = self.pairs["S"]
        nd = self.plan["groups"][S[0]]["node"]
        base = int(self.plan["layout"]["case_base"][str(nd)])
        for n in sorted({cfg.c_pages, max(cfg.pieces)}):
            self.run_seq(f"e/S/mean/n{n}", [("S", *S)], "mean", n, 0, {"S": (nd, base)}, "S", scribble=True)

    # -------------------------------------------------------------- (t), plan 31 step 1
    def t_waves(self, size: str) -> list:
        """The record's gather units in record order (t_gather-page units (record pages [j0, j1)), the rings, the KDA
        state) in t_waves[size] waves of whole units; the last wave holds the rings and KDA."""
        cfg, n = self.cfg, self.cfg.t_reqs[size]
        units = [("pages", j, min(j + cfg.t_gather, n)) for j in range(0, n, cfg.t_gather)]
        per = -(-len(units) // cfg.t_waves[size])
        waves = [units[i:i + per] for i in range(0, len(units), per)]
        waves[-1] = waves[-1] + [("rings",), ("kda",)]
        return waves

    def t_launch(self, slc, units: list, pages: list, slot: int) -> tuple:
        """Every gather of `units` launched (the served regions, no wait) -> items [(record view, output, counter
        or None)] in record order, and the index tensors the launches read."""
        g, H, items, hold = self.geom, self.H, [], []
        for u in units:
            if u[0] == "pages":
                outs, idx = self.x.pack_pages(pages[u[1]:u[2]])
                views, c = [slc.page_layer(j, i) for j in range(u[1], u[2]) for i in range(g.layers)], (H.C_PAGES, u[2])
            elif u[0] == "rings":
                (out, idx), c = self.x.pack_rings(slot), None
                outs, views = [out], [slc.rings()]
            else:
                (outs, idx), c = self.x.pack_kda(slot), (H.C_TAIL, 1)
                views = [slc.conv()] + [slc.ssm(a, b) for a, b in g.ssm_groups()]
            assert len(outs) == len(views), (u[0], len(outs), len(views))
            hold.append(idx)
            items += [(v, t, c if k == len(outs) - 1 else None) for k, (v, t) in enumerate(zip(views, outs))]
        return items, hold

    def t_slices(self, size: str) -> list:
        """This rank's slices for one phase of `size`: one per record, in its region of the arena (layout)."""
        node, off = self.plan["layout"]["t"][str(self.rank)]
        sb = self.geom.slice_bytes(self.cfg.t_reqs[size])
        return [self.H.Slice(self.arenas[node], off + j * sb, self.geom)
                for j in range(self.cfg.t_chains // self.cfg.t_waves[size])]

    def t_phase(self, export: bool, size: str, slices, pool) -> dict:
        """t_chains chains of (c)'s prefill-like regions; with `export`, each boundary (nothing in flight) first joins
        the copy handed off at the previous one, launches one wave's gathers, waits for the last, hands the outputs to
        the helper thread, then starts the chain. -> per chain its times, the records completed, the copy pending."""
        cfg, now = self.cfg, time.perf_counter
        pf, cw = self.compiled("pf_region", r_pf_region), self._chain_weights()
        pages, waves = list(range(*cfg.t_src[size])), self.t_waves(size)
        chains, recs, pend, rec = [], [], None, None
        for k in range(cfg.t_chains):
            tb0, b = now(), dict(k=k, wall=time.time())
            if export:
                if pend is not None:
                    b["join_s"], pend = self.t_join(pend, recs), None
                wi = k % len(waves)
                if wi == 0:
                    rec = dict(k=k // len(waves), tb0=tb0, waves=[])
                    slices[rec["k"]].begin(1000 * self.rank + k, cfg.t_reqs[size])
                t1 = now()
                items, hold = self.t_launch(slices[rec["k"]], waves[wi], pages, cfg.p_slot)
                t2 = now()
                self.wait(items[-1][1])  # the last gather (executions retire in order: every one of them has run)
                t3 = now()
                pend = dict(fut=pool.submit(t_copy, slices[rec["k"]], items, now), items=items, hold=hold, rec=rec,
                            last=wi == len(waves) - 1, t_submit=now())
                b.update(launch_s=t2 - t1, gather_wait_s=t3 - t2, wave=wi)
            tb1 = now()
            outs, y = deque([cw["x"]]), cw["x"]
            for i in range(cfg.regions):
                y = pf(y, cw["w"], cfg.pf_k)
                outs.append(y)
                if i >= cfg.lag:
                    self.wait(outs[-1 - cfg.lag])
                    while len(outs) > cfg.lag + 1:
                        outs.popleft()
            self.wait(y)
            te = now()
            b.update(boundary_s=tb1 - tb0, chain_s=te - tb1, period_s=te - tb0)
            chains.append(b)
        return dict(chains=chains, recs=recs, pend=pend)

    def t_join(self, pend: dict, recs: list, after: bool = False) -> float:
        """A wave's copy joined on the main thread, which drops its outputs and index tensors here -> the wait."""
        w0 = time.perf_counter()
        r = pend["fut"].result(timeout=self.cfg.t_join_s)
        wait = time.perf_counter() - w0
        pend["items"].clear()
        pend["hold"].clear()
        rec = pend["rec"]
        rec["waves"].append(dict(bytes=r["bytes"], copy_s=r["t1"] - r["t0"], start_delay_s=r["t0"] - pend["t_submit"],
                                 max_item_s=r["max_item_s"], d2h_GBps=r["bytes"] / max(r["t1"] - r["t0"], 1e-9) / 1e9,
                                 join_wait_s=wait, after=after))
        if pend["last"]:
            rec["latency_s"] = r["t1"] - rec.pop("tb0")
            recs.append(rec)
        return wait

    def t_verify(self, name: str, size: str, slices) -> None:
        """Every record this rank exported in the phase: counters complete, blake2b equal to the source's (read
        through the host tier's regions); every rank's verdict gathered; a difference stops the job (rc 3)."""
        npg, H = self.cfg.t_reqs[size], self.H
        bad = [j for j, s in enumerate(slices or []) if s.get(H.C_PAGES) != npg or s.get(H.C_TAIL) != 1
               or self.rec_digest(s, npg) != self.src_t[size]]
        self.res["t"]["slices"] += len(slices or [])
        self.res["bitwise_runs"] += 1
        flags = self.gather(bad)
        if any(flags):
            self.res["bitwise_ok"] = False
            self.fail(f"bitwise mismatch in t/{name}: records per rank {flags}")

    def t_dcheck(self, size: str) -> None:
        """r6's untimed import: this rank's first record of the size's last export (2-page pieces, the served import
        regions) into t_dst and d_slot, poisoned first, read back through the host tier's regions = the source."""
        cfg = self.cfg
        dst = list(range(*cfg.t_dst[size]))
        self.poison(dst, cfg.d_slot)
        self.import_seq(self.t_slices(size)[0], dst, cfg.d_slot, cfg.t_gather)
        self.res["t"]["dcheck"][size] = ok = self.dev_digest(dst, cfg.d_slot) == self.src_t[size]
        if not all(self.gather(ok)):
            self.res["bitwise_ok"] = False
            self.fail(f"bitwise mismatch in t/import/{size}")

    def t_hbm(self) -> dict:
        """r5: free HBM (allocate until refused, as bench.dpool) with nothing held, then with each size's largest wave
        of gather outputs launched, waited and held."""
        if self.cfg.dry:
            return {}
        from types import SimpleNamespace

        from merlin.serving.glm5_flash.bench.dpool import free_hbm_bytes

        eng, out = SimpleNamespace(dev=self.dev), {}
        out["none"] = round(free_hbm_bytes(eng)[0] / 2**30, 3)
        for size in self.cfg.t_sizes:
            w = max(self.t_waves(size), key=lambda u: sum(x[2] - x[1] if x[0] == "pages" else 0.7 for x in u))
            items, hold = self.t_launch(self.t_slices(size)[0], w, list(range(*self.cfg.t_src[size])), self.cfg.p_slot)
            self.wait(items[-1][1])
            out[size] = dict(held=round(sum(t.numel() * t.element_size() for _, t, _ in items) / 2**30, 3),
                             free=round(free_hbm_bytes(eng)[0] / 2**30, 3))
            items.clear()
            hold.clear()
            self.rt.release_cached()
        return out

    def case_t(self):
        """Plan 31 step 1 (module doc, job 5)."""
        import faulthandler
        from concurrent.futures import ThreadPoolExecutor

        cfg, lead = self.cfg, self.rank == 0
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pd-d2h")
        pool.submit(int).result()  # (the helper thread exists before any window)
        self.src_t = {s: self.dev_digest(list(range(*cfg.t_src[s])), cfg.p_slot) for s in cfg.t_sizes}
        res = self.res["t"] = dict(phases=[], windows=[], dcheck={}, slices=0)
        self.barrier()
        t0, voted = time.time(), False  # warm-up: chains until every rank's last two differ < plateau (or the cap)
        while True:
            p = [c["chain_s"] for c in self.t_phase(False, "mean", None, None)["chains"]]
            if not voted and (abs(p[-1] / p[-2] - 1) < cfg.plateau or time.time() - t0 > cfg.warm_cap_s):
                voted = bool(self.store.add("t/warm", 1))
            if voted and self.store.add("t/warm", 0) >= self.world:
                break
        for size in cfg.t_sizes:
            slices = self.t_slices(size)
            order = [(f"{size}/warmT", "T2", -1)] + [
                (f"{size}/{a}{rd}{x}", a, rd) for rd in range(cfg.t_rounds)
                for a, x in (("A", "a"), ("T1", "a"), ("T2", "a"), ("T2", "b"), ("T1", "b"), ("A", "b"))]
            for name, arm, rd in order:
                export = arm == "T2" or (arm == "T1" and self.g == 0)
                if export:  # the slices this phase writes, scribbled: a record not written fails its check
                    for s in slices:
                        s.a.u8()[s.off:s.off + self.geom.slice_bytes(cfg.t_reqs[size])].fill_(0xA5)
                self.barrier()
                gate = self.quiet() if rd >= 0 else None
                for _ in range(3):  # a gate that waited (the chains cooled): re-warm, then gate again with the job idle
                    if not gate or not gate["waited"]:
                        break
                    self.t_phase(False, size, None, None)
                    gate = self.quiet()
                if lead and name == f"{cfg.t_sizes[0]}/A0a":
                    self.log(f"T_TIMED_START {datetime.datetime.now(datetime.timezone.utc):%H:%M:%SZ}")
                g0, w0 = self.graphs(), self.snap(lead)
                faulthandler.dump_traceback_later(cfg.t_phase_s, exit=True)
                ph = self.t_phase(export, size, slices, pool)
                w1 = self.snap(lead)
                if ph["pend"] is not None:  # (after the window: the last copy ran during the last chain)
                    self.t_join(ph.pop("pend"), ph["recs"], after=True)
                faulthandler.cancel_dump_traceback_later()
                ph.pop("pend", None)
                ph.update(name=name, arm=arm, round=rd, size=size, export=export, graphs_compiled=self.graphs() - g0)
                res["phases"].append(ph)
                if lead and rd >= 0:
                    res["windows"].append(dict(name=name, size=size, arm=arm, round=rd, gate=gate,
                                               **self.hl.window(w0, w1)))
                self.t_verify(name, size, slices if export else None)
                self.save()  # (every phase: a rank that dies later still leaves these)
                if self.rank in (0, cfg.group):
                    lat = [x["latency_s"] for x in ph["recs"]]
                    self.log(f"t/{name}: period {1e3 * statistics.mean(c['period_s'] for c in ph['chains']):.1f} ms, "
                             f"boundary max {1e3 * max(c['boundary_s'] for c in ph['chains']):.1f} ms"
                             + (f", TAIL {1e3 * statistics.median(lat):.1f} ms, D2H " + ", ".join(
                                 f"{w['d2h_GBps']:.2f}" for x in ph["recs"] for w in x["waves"]) if lat else "")
                             + (f", gate {gate.get('outside_pct')}%" if gate else ""))
            self.t_dcheck(size)
        if lead:
            self.log(f"T_TIMED_END {datetime.datetime.now(datetime.timezone.utc):%H:%M:%SZ}")
        res["hbm"] = self.t_hbm()
        pool.shutdown()
        self.barrier()

    # -------------------------------------------------------------- main
    def main(self):
        cfg = self.cfg
        self.build()
        self.populate()
        self.log(f"pools built: {self.geom.page_bytes} B/page, staging {self.x.staging_bytes() / 1e6:.0f} MB, "
                 f"node {self.node}, cpus {len(os.sched_getaffinity(0))}, arena page tables {self.res['populate']}")
        self.barrier()
        hb = threading.Thread(target=self._heartbeat, daemon=True)
        hb.start()
        self.compile_phase()
        self.selftest()
        self.save()
        self.res["case_t"] = {}
        if "a" in cfg.cases:
            t0 = time.time()
            self.case_a()
            self.res["case_t"]["a"] = [t0, time.time()]
            self.save()
        # P's source digests (after (a), which rewrites pages of T's P group; (t) takes its own)
        self.src_digest = {size: self.dev_digest(list(range(*cfg.p_src[size])), cfg.p_slot) for size in cfg.reqs
                           if set(cfg.cases) & set("bcde")}
        self.barrier()
        for name, fn in (("b", self.case_b), ("c", self.case_c), ("d", self.case_d), ("e", self.case_e),
                         ("t", self.case_t)):
            if name not in cfg.cases:
                continue
            t0 = time.time()
            self.log(f"case ({name}) ...")
            fn()
            self.res["case_t"][name] = [t0, time.time()]
            self.res[f"case_{name}_s"] = round(time.time() - t0, 1)
            self.save()
            self.barrier()
        self.log(f"done: {self.res['bitwise_runs']} bitwise checks, all equal: {self.res['bitwise_ok']}")
        self.save()
        self.barrier()

    def _heartbeat(self):
        """Prints while compiling (a silent compile is not a stall); exits the rank past the compile deadline."""
        t0 = time.time()
        while True:
            time.sleep(60)
            if self.phase not in ("init", "compile", "smoke"):
                return
            if time.time() - t0 > self.cfg.compile_deadline_s:
                self.log(f"STALL: still in phase {self.phase} after {self.cfg.compile_deadline_s:.0f} s")
                self.res["failed"] = f"compile deadline in phase {self.phase}"
                self.save()
                os._exit(4)
            self.log(f"(alive, phase {self.phase})")


def entries_stats(rk: Rank, tag, role, st) -> dict:
    return dict(tag=tag, role=role, **({k: st[k] for k in ("out_GBps", "d2h_GBps", "in_GBps", "h2d_GBps", "total_s")
                                         if st and k in st}))


def cell_line(d: dict) -> str:
    return " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in d.items())


def make_cfg(a) -> Cfg:
    cfg = Cfg.dry_cfg() if a.dry else Cfg()
    cfg.cases, cfg.dry_fallback = a.cases, bool(a.dry and a.dry_fallback)
    if set(a.cases) <= set("cet"):
        cfg.ngroups = 2  # (c) / (e) use pair S only; (t) one 4-chip block (G1, G2)
    return cfg


def rank_entry(a) -> int:
    import datetime as _dt

    cfg = make_cfg(a)
    plan = json.loads(Path(a.plan).read_text())
    g = plan["groups"][a.rank // cfg.group]
    cap = set(parse_cpulist(CAP))
    if not cfg.dry:  # this rank on its device's node, off the cap CPUs
        from merlin.serving.glm5_flash.service import pd_handoff as H

        cpus = (set(H.node_cpus(g["node"])) & set(os.sched_getaffinity(0))) - cap
        if cpus:
            os.sched_setaffinity(0, cpus)
    import torch
    import torch.distributed as dist

    torch.set_num_threads(4 if not cfg.dry else 1)
    a.store_timeout = _dt.timedelta(seconds=cfg.compile_deadline_s + 600)
    a.store = dist.TCPStore("127.0.0.1", a.port, None, False, a.store_timeout)  # no process group (module doc)
    assert not dist.is_initialized()
    rk = Rank(a, cfg, plan)
    rk.log(f"core {os.environ.get('NEURON_RT_VISIBLE_CORES')} group {g['name']} node {g['node']} cwd {os.getcwd()}")
    try:
        rk.main()
    except SystemExit:
        raise
    except BaseException as e:  # noqa: BLE001 - recorded, then a non-zero exit
        import traceback

        rk.res["failed"] = f"{type(e).__name__}: {e}"
        rk.res["traceback"] = traceback.format_exc()
        rk.save()
        rk.log("ERROR", traceback.format_exc())
        os._exit(1)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR") or ".")
    ap.add_argument("--dry", action="store_true", help="the protocol on CPU (12 ranks, small pools): no measurement")
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--world", type=int, default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--cases", default="abcde", help="the cases to run (job 4: c; plan 31 job 5: t)")
    ap.add_argument("--dry-fallback", action="store_true", help="--dry: the static KDA import regions fail to compile")
    a = ap.parse_args()
    if a.rank is not None:
        raise SystemExit(rank_entry(a))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = make_cfg(a)
    print(f"pd_xfer_probe: cfg {json.dumps(asdict(cfg))}", flush=True)
    print(f"validity line (frozen): {T_VALIDITY if 't' in cfg.cases else VALIDITY}", flush=True)
    if "t" in cfg.cases:
        print(f"(t) lines: {T_LINES}", flush=True)
    raise SystemExit(supervise(cfg, out))


if __name__ == "__main__":
    main()
