"""glm-agentx-uc-c32 plan 15 stages 2-3: the P/D hand-off loopback (one command job, 32 cores).

Stage 3 (job 2): first the P-POOL CHECK, then the loopback.
- P-pool check (the lead's frozen condition on the 156-page arena): 32 ranks start the prefill pool's profile
  (AGENTX_UC_C32_PD_P) as worker.main starts a pool rank (the self-test, the hand-off regions with the import staging
  freed, the warm-up, the determinism cases); then the streamed export's most in-flight gather outputs (the pump's two
  adjacent units, the largest pair) are held while the free-HBM probe runs. Line: >= 0.4 GiB free on every rank.
- Loopback: one 32-rank AGENTX_UC_C32_COLO engine (the colocated replica: its NEFFs, its TP8 groups and its world-32 EP
  group; no new collective group) plays both pools in lockstep phases. A phase is one worker.serve_spec loop on every
  rank over a fresh scheduler of the service's own classes (pd_sched.scheduler_class) with the served hand-off attached
  (pd_xfer.attach_rank: STREAMED since stage 3, its pieces between each step's launch and its read): P
  (PrefillScheduler, the colocated prefix config) prefills and exports each record into two memfd arenas (one per NUMA
  node, prefaulted from that node's CPUs); D (DecodeScheduler) imports records into the same or other DP groups and
  decodes; C (ReplicaScheduler) is the colocated control. Rank 0's link to its worker.Leader is the router (plan 12's
  ExtentAllocator). Every hand-off carries per-slice blake2b-16 digests (P's record, D's received bytes, D's readback of
  its pools, checked at the streamed import's completion): a difference exits every rank with 123. Startup mirrors
  worker.main, with the hand-off regions compiled and round-tripped bit for bit (pd_xfer.warm) before the warm-up.
  Ranks are placed by the pools' numa_place (pd_roles.place_rank); the supervisor, its sampler and the ranks stay off
  plan 12's CAP CPUs.

Cases (stage 2's frozen lines, again in stage 3: 1a digests, 1b same group bitwise vs C, 1c cross group reported,
L4-L7; stage 3's timed line):
  L1 the P->D self-test prompt; L2 2k / 18k / 131k text; L3 a 3-turn session (P and C keep their prefix caches over
     the turns): P on all 4 groups at once (one request per group: block 0); D phases "id" (g -> g at a fresh slot and
     extent: 1b), "pair" (0<->1, 2<->3) and "cross" (0<->2, 1<->3) (1c); C on all 4 groups. The 131k prompts (and L4)
     are prefilled twice: P's record digests run to run (plan 19's union kernels; information).
  L4 the check's v400k_t1 (its pinned ~400k-token text and needle): P on group 1 -> D on group 3; C on group 3.
  L5 3 records imported into group 0 (the first ends first), then one into group 1: its join drains the pipeline and
     the fresh launch must hold group 0's other two requests in blocks 0-1.
  L6 an import queued and cancelled during decode, a max_tokens 1 request, a cancel mid-decode: D's slots and arena
     and the router's allocator return to their start values.
  timed (not before --timed-not-before; the lead's gate ruling): windows of --iters pipelined spec iterations
     (worker.spec_full_plan at the 131k bucket, each fed on device from the one before, as the served D loop's), with
     (A) or without (B) one streamed import piece on every rank between each launch and the previous read (the served
     pd_xfer.RankXfer._piece: a 131k-token record into request slot 4, restarted after its last piece); ABBA twice.
     Line: the A - B iteration time <= +2 ms and <= +3%.
  L7 (last) one byte of a record flipped before its import: every rank exits 123.
Plan 31 step 2 / 2b (`--pcheck-first 1 --ptimed 1 --repeats 0 --timed-not-before 0`): the P-pool part runs first, on
the prefill pool's profile, with the THREADED export (pd_xfer.ThreadedExport): the free-HBM probe with EXPORT_CAP of
gather outputs held (`hold_cap`; 2b: KILL below 1.0 GiB), a host-side profile of the gather launches (`launch_profile`,
untimed: index H2D, region call and views, at an event boundary and at the pump point, a cProfile on one rank per
group; no device profile), then the timed export arms (`p_timed`): full-width served P steps (2048 rows at 393k in every
DP group: the profile's TP8 / EP32 collectives) with, at each step boundary (nothing in flight, as the "pd_export"
event), no export (A), one mean record (6 pages per rank) exported by group 0 (T1) or by all four groups at once (T4),
through the served RankXfer: step 2b launches each record's gathers at the pump point of the step before its event
(the requests in the scheduler's `ready`), so the event only waits on retired outputs and hands them to the helper
thread (which builds the views and copies); A T1 T4 T4 T1 A x3, 8 steps per window, each window behind plan 12's job-4
pre-window gate; every record checked against the blocking export of the same state (a difference: STOP, nothing more
runs). Lines (the lead's, frozen 12-21 21:32Z; `p_summary`): event -> TAIL (per record, the max over its group's 8
ranks) <= 150 ms (T1), <= 300 ms (T4); the T1 / T4 inflation is reported for planner-export's pricing (the governing
value line, P_VALUE); KILL on any runtime error or timeout in a rank log (`nrt_errors`: outside the free-HBM probes'
allocation refusals) or free HBM < 1.0 GiB with the cap held; step 2's T1 <= +2% / T4 <= +3% are information. Then the
loopback above checks 1a / 1b / L4-L7 through the threaded export (its requests carry digests: each export is joined at
its event), without the prefill repeats or the D timed part.
Plan 37 (`--pcheck-first 1 --pdrop 1 --ptimed 0 --loopback 0`): after the P-pool part's startup and its free-HBM probes,
two arms of D_ROUNDS rounds (`p_drops`), the same records, P steps and events in both: "control" launches nothing ahead
(no drop), then "drop" forces the drop sites of a launched-ahead wave: S1 its request leaves `ready` (a cancel: the next
pump's `_prelaunch`), S2 another request's event needs its room, S4 a 2-wave record's next wave needs its room in the
pump that launched it (its gathers queued behind the P step's tail regions), S3 `drain`; every site on every rank of
every DP group, each dropped request then exported by its own event. Every record is checked against the blocking export
of the same state (a correctness probe: nothing is timed or gated); a mismatch keeps its failing conditions, its
differing bytes and their first place (page, layer, rings or KDA state), and the verdict of a reference taken again at
once and a second read of the slice (j97's follow-up); the 2-wave record's waves are compared apart. In pcheck.json
"drops" and the PDROP_SUMMARY / PDROP_MISMATCH / PDROP_W3 lines; exit 1 unless its verdict is PASS; no loopback part.
Outputs (--out, default $VIBESYS_ARTIFACTS_DIR): pd_loopback.json (verdicts and measurements), pd_loopback_rank0.json
(rank 0's raw results), pcheck.json (the P-pool check), lb_r<NN>.log / pc_r<NN>.log, outside.jsonl (1 s host
samples). --dry: the CPU stub (8 ranks, TP 2) and short prompts, a CPU run of the script itself.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

from merlin.serving.glm5_flash.bench import pd_xfer_probe as X

MOD = "merlin.serving.glm5_flash.bench.pd_loopback"
ROOT = Path(__file__).resolve().parents[4]
PROFILE, PLACE_PROFILE = "AGENTX_UC_C32_COLO", "AGENTX_UC_C32_PD_D"  # the loopback's engine; its placement
P_PROFILE = "AGENTX_UC_C32_PD_P"  # the P-pool check's (156-page arena; its own numa_place)
PCHECK_LINE_GIB = 1.0  # plan 31 step 2 (information): min free HBM per rank with EXPORT_CAP of outputs held
# plan 31 step 2: the prefill pool's timed export arms (module docstring, "ptimed")
P_STEP = (2048, 393216)  # (rows, context) of the timed P step: a served 2048-row chunk (j60 warm: 824 ms; j75 mean 803)
P_MEAN_N = 48 * 2048 - 2  # the mean record (plan 31 step 1's): 6 pages per rank of the CP-8 arena, 179 MB per rank
P_REC_PAGE = 1152  # its extent's first logical page (a CP stripe): past the [0, 192) the timed step reads, < 156 x 8
P_CAP_N, P_CAP_PAGE = 38 * 8 * 2048 - 2, 896  # the largest one-wave record (19 two-page units + rings + KDA per rank)
P_ARMS, P_ROUNDS, P_STEPS, P_WARM = ("A", "T1", "T4", "T4", "T1", "A"), 3, 8, 3
D_ROUNDS = 4  # plan 37: rounds per arm of the probe (module docstring, "pdrop")
D_ARMS = ("control", "drop")  # plan 37 (j97's follow-up): the no-drop control (nothing launched ahead), then drops
D_W_PAGE = 192  # plan 37: the 2-wave record's first logical page (a CP stripe past the [0, 192) the P step reads)
D_CHUNK = 64 << 20  # plan 37: bytes per comparison chunk (a mismatch's byte diff against its reference)
P_LINES = dict(t1_ms=150.0, t4_ms=300.0, info_t1_pct=2.0, info_t4_pct=3.0)  # the lead's frozen step-2b lines (21:32Z)
P_VALUE = ("the governing value line (lead 21:32Z): T1 / T4 inflation priced by planner-export's method (cal-006, 11 "
           "paired vs B, on C-prime): GO if C-prime + 31 >= +25.0%, KILL if < +23.0%, the lead decides in between")
NRT_BENIGN = ("allocat", "mem_usage_table", "memory breakdown", "print_lnc_hbm_details", "log_dev_mem", "dml_dump",
              "dml_driver_dump", "nrt_infodump")  # the free-HBM probes' refusals (allocate until refused) and dumps
INFL_LINE = (2.0, 3.0)  # the timed line: A - B iteration time <= 2 ms and <= 3 %
COMM_PORT, EXEC_TIMEOUT = 62700, "600"  # NEURON_RT_EXEC_TIMEOUT: the lead's ruling (colocated groups only)
MEAN_N = 131072  # the mean request: 64 pages, 8 per rank (4 page pieces + the tail per import)
GROUPS = (0, 1, 2, 3)
PERMS = {"id": (0, 1, 2, 3), "pair": (1, 0, 3, 2), "cross": (2, 3, 0, 1)}  # D group of P group g
CASES = (("L1", ("st",), 32, False), ("L2_2k", ("2k",), 64, False), ("L2_18k", ("18k",), 64, False),
         ("L2_131k", ("131k",), 64, True), ("L3", ("t1", "t2", "t3"), 32, False))
ORDER = "ABBACBBCCBBCABBA"  # A: pieces on every rank (the line); C: on DP group 1's ranks only (information); B: none
VALIDITY = ("the lead's stage-3 ruling: a timed window is VALID iff its gate sample, the outside load (host /proc/stat "
            "user+nice+system+steal minus the job container's cgroup cpu.stat usage) over the last 2 whole 1 s sampler "
            "intervals taken while every rank sat idle before the window, is <= 100% of one CPU (inside an enforced "
            "quiet window); NOT_COMPUTABLE if it is; the covering-interval reading, the cap CPUs' busy, cs/s and the "
            "window-boundary reading are reported only (j55: the A arm's own out-of-cgroup copy work reads as outside "
            "load); every window is INVALID if a rank's KDA import fell back to r_kda_scatter (PD_KDA_FALLBACK)")


def _fallback(eng):
    """Plan 12's KDA import fallback on this rank (None: the static per-slot form, or the CPU stub)."""
    return getattr(eng.handoff(), "kda_fallback", None) if hasattr(eng, "handoff") else None


def build_prompts(dry: bool):
    """Every case's token ids, and the tokenizer's decode (None in --dry)."""
    from merlin.serving.glm5_flash.service import selftest_pd

    if dry:
        def syn(n, s):
            return [(1000 + 7919 * i + 104729 * s) % 150000 for i in range(n)]

        t1 = syn(3000, 5)
        t2 = t1 + syn(700, 6)
        return {"st": selftest_pd.prompt(), "2k": syn(2048, 1), "18k": syn(18000, 2), "131k": syn(36000, 3),
                "t1": t1, "t2": t2, "t3": t2 + syn(700, 7), "v400k": syn(60000, 4), "short": syn(4096, 8),
                "answer": None, "forbidden": []}, None
    sys.path.insert(0, str(ROOT / ".vibesys" / "evaluators" / "glm5-flash"))
    import vlong  # (the check's pinned very-long cases, read only)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.environ.get("GLM_MODEL_DIR", "/model"))

    def enc(s):
        return tok(s, add_special_tokens=False).input_ids

    case = vlong.load_cases()["v400k_t1"]
    v = enc(case["prompt_text"])
    assert len(v) == case["prompt_tokens"], (len(v), case["prompt_tokens"])
    q = enc(vlong.question("TUNDRA") + vlong.ASSIST)
    more = enc("Noted, I will keep reviewing the repository.<|user|>Here is the next part of the repository:\n\n")

    def head(n):
        return v[:n - len(q)] + q

    t1 = head(20000)
    t2 = t1 + more + v[30000:31500] + q
    return {"st": selftest_pd.prompt(), "2k": head(2048), "18k": head(18000), "131k": head(MEAN_N - 72),
            "t1": t1, "t2": t2, "t3": t2 + more + v[40000:41500] + q, "v400k": v, "short": head(4096),
            "answer": case["answer"], "forbidden": case["forbidden"]}, tok.decode


# ------------------------------------------------------------------------------------------------------ the ranks
def rank_main(a) -> None:
    from merlin.serving.glm5_flash.service import pd_roles

    placed = pd_roles.place_rank(print)  # first, before torch (the pools' numa_place convention)
    import datetime

    import torch
    import torch.distributed as dist

    from merlin.serving.glm5_flash.service import pd_xfer, selftest
    from merlin.serving.glm5_flash.service import settings as S
    from merlin.serving.glm5_flash.service import worker as W

    torch.set_num_threads(int(os.environ.get("GLM_RANK_THREADS", "4")))
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{a.port}", rank=a.rank, world_size=a.world,
                            timeout=datetime.timedelta(hours=6))
    log = W._logger(f"lb.{a.rank}")
    log(f"core {os.environ.get('NEURON_RT_VISIBLE_CORES')} cwd {os.getcwd()} placement {placed}")
    ecfg, prof, stub = S.engine_config(), S.profile(), S.stub_enabled()
    t = [time.time()]
    eng = W.build_engine(ecfg, a.rank, ecfg.world, log)
    t.append(time.time())
    st = selftest.run_engine(eng, a.rank, ecfg.world, log, None, stub=stub, release=None if stub else W._release_quiet)
    W._release(log, "self-test")
    if hasattr(eng, "alloc_pools"):
        eng.alloc_pools()
    t.append(time.time())
    pd_warm = pd_xfer.warm(eng, ecfg, a.rank, log, keep_staging=a.mode != "pcheck")  # (before the warm-up: no
    # warm-up collective waits on a compile; the P-pool check frees the import staging, as the prefill pool does)
    warm_all = W.replica_gather({k: pd_warm.get(k) for k in ("ok", "static_slots", "kda_fallback", "regions_s")})
    t.append(time.time())
    warmed, timing = W.warmup(eng, ecfg, None, log)
    if not stub:
        W._release_quiet()
    det = selftest.run_determinism(eng, ecfg, a.rank, log, None, combine=W.replica_failures, gather=W.replica_gather,
                                   admit=eng.on_admit if stub else None, stub=stub, fb=W.pipeline_launcher(eng))
    W._release(log, "warm-up")
    mine = W.free_hbm_probe(eng, log)
    free = W.replica_gather(mine) if mine is not None else None  # (every rank's, as worker.main reports them)
    t.append(time.time())
    bar = lambda: dist.all_reduce(torch.zeros(1))  # noqa: E731 - a gloo barrier (dist.barrier trips the device hooks)
    if a.mode == "pcheck":
        held, finish = hold_cap(eng, ecfg, a.rank)  # plan 31: EXPORT_CAP of gather outputs held
        with_held = W.free_hbm_probe(eng, log) if held is not None else None
        finish()
        rows = W.replica_gather(dict(rank=a.rank, core=os.environ.get("NEURON_RT_VISIBLE_CORES"), free_gib=mine,
                                     free_held_gib=with_held, held=held))
        res = None
        if a.rank == 0:
            low = [r["free_held_gib"] for r in rows if r["free_held_gib"] is not None]
            res = dict(profile=prof.name, arena_pages=ecfg.arena_tokens // pd_xfer.PAGE, line_gib=PCHECK_LINE_GIB,
                       min_free_held_gib=min(low) if low else None,
                       verdict=None if not low else "PASS" if min(low) >= PCHECK_LINE_GIB else "FAIL", ranks=rows,
                       seconds=dict(engine=t[1] - t[0], selftest=t[2] - t[1], pd_warm=t[3] - t[2], warmup=t[4] - t[3]),
                       selftest=st, determinism=det, warm_all=warm_all, warm_ms=timing, placement=placed)
            (Path(a.out) / "pcheck.json").write_text(json.dumps(res, default=str))
        bar()
        if a.ptimed:  # plan 31 step 2: the timed export arms (every rank)
            gc.collect()
            gc.disable()  # (as worker.serve while serving)
            pt = p_timed(a, NS(ecfg=ecfg, eng=eng, rank=a.rank, log=log, bar=bar))
            gc.enable()
            if a.rank == 0:
                res.update(timed=pt, stop=pt.get("stop"))
                (Path(a.out) / "pcheck.json").write_text(json.dumps(res, default=str))
            bar()
        if a.pdrop:  # plan 37: the forced drop sites of a launched-ahead wave (every rank)
            gc.collect()
            gc.disable()  # (as worker.serve while serving)
            pdr = p_drops(a, NS(ecfg=ecfg, eng=eng, rank=a.rank, log=log, gather=W.replica_gather))
            gc.enable()
            if a.rank == 0:
                res.update(drops=pdr)
                (Path(a.out) / "pcheck.json").write_text(json.dumps(res, default=str))
            bar()
        log("pcheck done")
        return
    bar()
    log("loopback: warm-up done")
    cap = prof.rows_per_group if prof.rows_per_group is not None else W.cap_probe(eng, ecfg, a.rank, log)[0]
    spec = S.spec_config() if getattr(ecfg, "dp_spec", False) else None  # (worker.serve's)
    assert spec is not None, "the loopback runs worker.serve_spec: the profile's MTP iterations"
    c = NS(eng=eng, ecfg=ecfg, prof=prof, stub=stub, rank=a.rank, log=log, warmed=warmed, cap=cap, spec=spec, bar=bar)
    B = None
    if a.rank == 0:
        B = Bench(a, c, dict(seconds=dict(engine=t[1] - t[0], selftest=t[2] - t[1], pd_warm=t[3] - t[2],
                                          warmup=t[4] - t[3]), selftest=st, determinism=det, warm_all=warm_all,
                             free_hbm_gib=free, placement=placed, warm_ms=timing))
    script = B.script() if B else None
    while True:
        box = [next(script, None) if B else None]
        dist.broadcast_object_list(box, src=0)
        if box[0] is None:
            break
        (timed if box[0]["kind"] == "timed" else run_phase)(box[0], c, B)
    if B:
        B.save()
    bar()
    log("loopback done")


def hold_cap(eng, ecfg, rank: int):
    """The P-pool check (plan 31): the largest one-wave record's gather outputs on this rank (EXPORT_CAP: 19 two-page
    units, the rings and KDA state of a ~622k-token request), launched through the served export regions, waited and
    held until finish(). -> (info, finish); (None, no-op) on the CPU stub."""
    import types

    from merlin.serving.glm5_flash.service import pd_handoff as H
    from merlin.serving.glm5_flash.service import pd_xfer

    if not hasattr(eng, "handoff"):
        return None, lambda: None
    rec = pd_xfer.record_of(eng, rank % ecfg.tp, ecfg.tp, pd_xfer.cp_of(ecfg))
    s = types.SimpleNamespace(rid=1, group=rank // ecfg.tp, slot=ecfg.slots - 1, base=P_CAP_PAGE * pd_xfer.PAGE,
                              pre=P_CAP_N)
    sb = rec.x.geom.slice_bytes(len(rec.pages(s.base, s.pre)))
    a = H.Arena.create(sb, "glm_pd_pcheck")
    pages, waves = rec.export_units(s, 1, 1 << 20)
    items, hold = rec.export_items(rec.export_slice(a, 0, sb, s, pages), pages, rec.export_gather(pages, s.slot,
                                                                                                 waves[0]))
    pd_xfer.wait(items[-1][1])
    nb = sum(o.numel() * o.element_size() for _, o, _ in items)

    def finish():
        items.clear()
        hold.clear()
        a.close()

    return dict(pages=len(pages), bytes=nb, cap=pd_xfer.EXPORT_CAP), finish


def p_timed(a, c) -> dict | None:
    """Plan 31 step 2's timed arms on the prefill pool's profile (module docstring), every rank in lockstep (each
    timed P step carries the profile's TP8 / EP32 collectives); rank 0 gates, times and returns the results."""
    import datetime
    import types

    from merlin.serving.glm5_flash.service import pd_xfer
    from merlin.serving.glm5_flash.service import worker as W
    from merlin.serving.glm5_flash.service.scheduler import PrefillChunk

    e, eng, rank, perf, log = c.ecfg, c.eng, c.rank, time.perf_counter, c.log
    g, tp = rank // e.tp, e.tp
    x = pd_xfer.RankXfer(eng, e, rank, log)  # (the served export, outside a scheduler: its events are recorded only)
    x.stream(types.SimpleNamespace(role="prefill", dp=e.dp, apply_events=lambda ev: None, ready={}))  # (step 2b: the
    # prefilled requests waiting for their export, as PrefillScheduler.ready: the pump launches their gathers ahead)
    X_, C_ = P_STEP
    st0 = C_ - X_
    assert e.prefill_shape([(st0, X_)]) == (X_, C_), e.prefill_shape([(st0, X_)])
    items = [PrefillChunk(0, st0, [(1000 + 7919 * i) % 150000 for i in range(X_)]) for _ in range(e.pgroups)]
    nodes = [int(v) for v in a.nodes.split(",")]
    sb = pd_xfer.slice_bytes(pd_xfer.geometry_of(eng, e), P_MEAN_N)  # (one size for the pool: the router's)
    base = P_REC_PAGE * pd_xfer.PAGE

    def ext(gg: int, k: int) -> dict:  # group gg's k-th record of a window: its node's arena, after the other groups'
        ka = nodes[gg] % len(x.arenas)
        idx = [h for h in range(e.dp) if nodes[h] % len(x.arenas) == ka].index(gg)
        return pd_xfer.Extent(ka, (idx * P_STEPS + k) * tp * sb, sb, tp).to_dict()

    ref = pd_xfer.Arena.create(sb, "glm_pd_ptimed_ref")
    want = x.rec.write(ref, 0, sb, types.SimpleNamespace(rid=1, group=g, slot=e.slots - 1, base=base, pre=P_MEAN_N),
                       True)  # the blocking export (plan 12's Exporter) of the same state: every record must equal it
    ref.close()
    rid = [100]

    def window(arm: str, steps: int):
        per, bnd, pmp, mine = [], [], [], []
        exp = [] if arm == "A" else [0] if arm == "T1" else list(range(e.dp))
        r0 = rid[0] + 1
        recs = []
        for _ in range(steps):  # (one record per exporting group per step boundary)
            recs.append({})
            for gg in exp:
                rid[0] += 1
                recs[-1][gg] = types.SimpleNamespace(rid=rid[0], group=gg, slot=e.slots - 1, base=base, pre=P_MEAN_N)
        if g in exp:  # (this rank's slices of the window, scribbled: a record not written fails its check)
            for k in range(steps):
                ar, off = x._slice(ext(g, k))
                ar.u8()[off:off + sb].fill_(0xA5)
        if recs and exp:  # record 0: prefilled before the window, its gathers launched ahead (untimed: the pump
            x.sched.ready = {r.rid: r for r in recs[0].values()}  # before its event)
            x.pump(False)
        for k in range(steps):
            t0 = perf()
            for gg in exp:  # the event batch: every rank applies every group's "pd_export" (only gg's ranks work)
                r = recs[k][gg]
                x.sched.ready.pop(r.rid, None)
                x._export_begin(r, ext(gg, k), None)
                if gg == g:
                    mine.append((r.rid, ext(gg, k)))
            t1 = perf()
            h = eng.prefill_launch(items)
            if k + 1 < steps and exp:  # (the records the next boundary exports: prefilled during this step)
                x.sched.ready.update({r.rid: r for r in recs[k + 1].values()})
            t2 = perf()
            x.pump(True)  # (the served pump point, between the step's launch and its read: landed copies joined, the
            t3 = perf()  # next records' gathers launched ahead, under the step's queued tail regions)
            eng.collect(h)
            t4 = perf()
            per.append(t4 - t0)
            bnd.append(t1 - t0)
            pmp.append(t3 - t2)
        x.drain()  # (untimed: the last step's copies)
        bad = []
        for r_id, xd in mine:
            ar, off = x._slice(xd)
            if ar.get(off + pd_xfer.C_TAIL) != 1 or ar.get(off + pd_xfer.H_RID) != r_id or x.rec.received(ar, off) \
                    != want:
                bad.append(r_id)
        return per, bnd, bad, (r0, rid[0]), pmp

    hl, quiet, res = X.HostLoad(), [a.quiet_wait_s], dict(windows=[], stop=None)

    def gate() -> dict | None:
        """Plan 12's job-4 gate on rank 0, every other rank idle at the barrier (as Bench.gate)."""
        if rank != 0:
            return None
        t_idle, waited = time.time(), 0.0
        while True:
            w = X.quiet_idle(Path(a.out) / "outside.jsonl", t_idle, 2)
            if w is None:
                if time.time() - t_idle > 30.0:
                    w = dict(mark="NOT_COMPUTABLE", why="no sampler rows since the ranks went idle")
                    break
                time.sleep(0.1)
                continue
            o = w.get("outside_pct")
            if o is None or o <= 100.0 or quiet[0] <= 0:
                break
            log(f"PTIMED quiet gate: outside {o}% with the job idle: wait 10 s")
            time.sleep(10.0)
            waited += 10.0
            quiet[0] -= 10.0
        return dict(waited=waited, **{k: w.get(k) for k in ("t0", "t1", "outside_pct", "cap_busy_pct", "mark")})

    c.bar()
    for arm in ("A", "T4"):  # warm-up (untimed): the step, the export path and the helper threads on every rank
        if any(W.replica_gather(window(arm, P_WARM)[2])):
            res["stop"] = f"bitwise mismatch in the warm-up ({arm})"
    res["launch_profile"] = W.replica_gather(launch_profile(x, eng, e, items, base, rank))  # (untimed)
    if rank == 0:
        log(f"PTIMED start {datetime.datetime.now(datetime.timezone.utc):%H:%M:%SZ}")
    for rd in range(P_ROUNDS):
        for arm in P_ARMS:
            if res["stop"]:
                break
            c.bar()
            gt = gate()
            c.bar()
            s0 = hl.snap() if rank == 0 else None
            per, bnd, bad, rids, pmp = window(arm, P_STEPS)
            s1 = hl.snap() if rank == 0 else None
            flags = W.replica_gather(bad)
            if rank == 0:
                res["windows"].append(dict(arm=arm, round=rd, rids=rids, gate=gt, t0=s0["t"], t1=s1["t"],
                                           load=hl.window(s0, s1), period_ms=[round(1e3 * v, 3) for v in per],
                                           boundary_ms=[round(1e3 * v, 3) for v in bnd],
                                           pump_ms=[round(1e3 * v, 3) for v in pmp]))
                log(f"PTIMED {arm} round {rd}: step {1e3 * statistics.mean(per):.1f} ms, boundary max "
                    f"{1e3 * max(bnd):.2f} ms, gate {(gt or {}).get('outside_pct')}%")
            if any(flags):
                res["stop"] = f"bitwise mismatch in {arm} round {rd}: {[(r, f) for r, f in enumerate(flags) if f][:4]}"
    if rank == 0:
        log(f"PTIMED end {datetime.datetime.now(datetime.timezone.utc):%H:%M:%SZ}")
    logs = W.replica_gather(dict(group=g, log=list(x.export_log), stats=x.stats))
    if x._pool is not None:
        x._pool.shutdown()
    if rank != 0:
        return None
    res.update(ranks=logs, want_rank0=want.hex(), step=P_STEP, mean_n=P_MEAN_N, slice_bytes=sb)
    res["summary"] = p_summary(res)
    return res


def launch_profile(x, eng, e, items, base, rank: int) -> dict:
    """Plan 31 step 2b: where a mean record's gather launches spend host time on this rank of the served engine (j80:
    16.5 ms for its 5 gathers against step 1's 4.5 ms for the same regions). Per launch: its index tensor (the H2D of
    `HandoffXfer._i32`) and the compiled region's call (dynamo's guards, the runtime's launch, its outputs' allocation);
    the record's views (the main-thread form of the copy items); 6 times at an event boundary (nothing in flight) and 6
    at the pump point (a served step launched, its tail regions queued); the device allocator's counters around them;
    on one rank per group a cProfile of 4 boundary launches. Host only: no NTFF or device profile."""
    import cProfile
    import io
    import pstats
    import types

    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.service import devmem, pd_xfer

    if not hasattr(eng, "handoff"):
        return dict(rank=rank, skipped="the CPU stub")
    perf, hx, g = time.perf_counter, x.rec.x, rank // e.tp
    s = types.SimpleNamespace(rid=1, group=g, slot=e.slots - 1, base=base, pre=P_MEAN_N)
    pages, waves = x.rec.export_units(s, 1, 1 << 20)
    fns = {"pages": ("pd_page_pack", E.r_page_pack), "rings": ("pd_ring_gather", E.r_ring_gather),
           "kda": ("pd_kda_pack", E.r_kda_pack)}
    sb = hx.geom.slice_bytes(len(pages))
    ar = pd_xfer.Arena.create(sb, "glm_pd_lprof")

    def one(rec):
        got = []
        for u in waves[0]:
            t0 = perf()
            idx = hx._i32(pages[u[1]:u[2]] if u[0] == "pages" else [s.slot])
            t1 = perf()
            args = ((hx.lats, hx.pks, idx) if u[0] == "pages" else (hx.riks, hx.rigs, idx) if u[0] == "rings" else
                    (hx.convs, hx.ssms, idx, hx.kda_group))
            o = hx._f(*fns[u[0]])(*args)
            t2 = perf()
            rec.setdefault(u[0], []).append((t1 - t0, t2 - t1))
            got.append((u, list(o) if isinstance(o, (tuple, list)) else [o], idx))
        t3 = perf()
        x.rec.export_items(x.rec.export_slice(ar, 0, sb, s, pages), pages, got)
        rec.setdefault("views", []).append(perf() - t3)
        pd_xfer.wait(got[-1][1][-1])
        got.clear()

    def summ(d):
        out = {k: dict(index_ms=round(1e3 * statistics.median(a for a, _ in v), 3),
                       call_ms=round(1e3 * statistics.median(b for _, b in v), 3), n=len(v))
               for k, v in d.items() if k != "views"}
        out["views_ms"] = round(1e3 * statistics.median(d["views"]), 3) if d.get("views") else None
        return out

    m0, bd, pp = devmem.alloc_stats(), {}, {}
    for _ in range(6):
        one(bd)
    for _ in range(6):
        h = eng.prefill_launch(items)
        one(pp)
        eng.collect(h)
    out = dict(rank=rank, group=g, units=len(waves[0]), boundary=summ(bd), pump=summ(pp), alloc_before=m0,
               alloc_after=devmem.alloc_stats())
    if rank % e.tp == 0:
        prof = cProfile.Profile()
        prof.enable()
        for _ in range(4):
            one({})
        prof.disable()
        for key, order, n in (("cprofile_tottime", "tottime", 22), ("cprofile_cumtime", "cumulative", 16)):
            buf = io.StringIO()
            pstats.Stats(prof, stream=buf).sort_stats(order).print_stats(n)
            out[key] = buf.getvalue()[-6000:]
    ar.close()
    return out


def p_summary(res: dict) -> dict:
    """The timed arms against P_LINES: a window is VALID iff its gate sample's outside load is <= 100% of one CPU; a
    round iff its 6 windows are (< 2 valid rounds: the timing lines are not evaluated); inflation = the arm's mean step
    period (boundary + step, rank 0's: the pool is lockstep) over A's - 1, per round and pooled over the valid rounds;
    latency = per record, the max over its group's 8 ranks of event -> TAIL (the router imports once every slice shows
    TAIL), median over the arm's records in valid windows."""
    def ms(xs):
        xs = sorted(xs)
        return dict(n=len(xs), median=round(statistics.median(xs), 3), p90=round(xs[int(0.9 * (len(xs) - 1))], 3),
                    max=round(xs[-1], 3)) if xs else None

    for w in res["windows"]:
        o = (w.get("gate") or {}).get("outside_pct")
        w["mark"] = "NOT_COMPUTABLE" if o is None else "ok" if o <= 100.0 else "INVALID"
    valid = [rd for rd in range(P_ROUNDS) if [w for w in res["windows"] if w["round"] == rd] and all(
        w["mark"] == "ok" for w in res["windows"] if w["round"] == rd) and len(
        [w for w in res["windows"] if w["round"] == rd]) == len(P_ARMS)]

    def mean_period(arm, rounds):
        v = [p for w in res["windows"] if w["arm"] == arm and w["round"] in rounds for p in w["period_ms"]]
        return statistics.mean(v) if v else None

    def infl(arm, rounds):
        a, t = mean_period("A", rounds), mean_period(arm, rounds)
        return None if a is None or t is None else round(100.0 * (t / a - 1.0), 3)

    rid_win = {r: w for w in res["windows"] for r in range(w["rids"][0], w["rids"][1] + 1)}
    tails, per_rank = {}, {"T1": [], "T4": []}
    other = {k: [] for k in ("ahead", "launch", "wait", "views", "copy", "join", "gbps")}
    for rk in res["ranks"]:
        for x in rk["log"]:
            w = rid_win.get(x["rid"])
            if w is None or w["mark"] != "ok":
                continue
            tails.setdefault((w["arm"], x["rid"], rk["group"]), []).append(1e3 * x["tail_s"])
            per_rank[w["arm"]].append(1e3 * x["tail_s"])
            for k in ("ahead", "launch", "wait", "views", "copy", "join"):
                other[k].append(1e3 * x.get(k + "_s", 0.0))
            if x["copy_s"] > 0:
                other["gbps"].append(x["bytes"] / x["copy_s"] / 1e9)
    lat = {arm: ms([max(v) for (a, _, _), v in tails.items() if a == arm]) for arm in ("T1", "T4")}
    ev = len(valid) >= 2
    i1, i4 = infl("T1", valid), infl("T4", valid)
    l1, l4 = (lat["T1"] or {}).get("median"), (lat["T4"] or {}).get("median")
    chk = lambda v, lim: None if not ev or v is None else v <= lim  # noqa: E731
    bit = not res.get("stop")
    v = dict(evaluated=ev, valid_rounds=valid, bitwise=bit,
             t1_tail_ms=dict(ms=l1, line=P_LINES["t1_ms"], ok=chk(l1, P_LINES["t1_ms"])),
             t4_tail_ms=dict(ms=l4, line=P_LINES["t4_ms"], ok=chk(l4, P_LINES["t4_ms"])),
             inflation_for_pricing=dict(t1_pct=i1, t4_pct=i4, rule=P_VALUE),
             info_t1_le_2pct=chk(i1, P_LINES["info_t1_pct"]), info_t4_le_3pct=chk(i4, P_LINES["info_t4_pct"]))
    v["verdict"] = ("STOP (a byte differs)" if not bit else "NOT EVALUATED (fewer than 2 valid rounds)" if not ev
                    else "FAIL (TAIL)" if not (v["t1_tail_ms"]["ok"] and v["t4_tail_ms"]["ok"])
                    else "TAIL lines PASS; the value line awaits pricing (inflation_for_pricing)")
    return dict(verdict=v, per_round={rd: dict(T1=infl("T1", [rd]), T4=infl("T4", [rd]),
                                               A_ms=round(mean_period("A", [rd]) or 0, 3)) for rd in range(P_ROUNDS)},
                step_ms={arm: round(mean_period(arm, valid) or 0, 3) for arm in ("A", "T1", "T4")},
                tail_ms=lat, tail_ms_per_rank={k: ms(v_) for k, v_ in per_rank.items()},
                boundary_ms={k: ms([b for w in res["windows"] if w["arm"] == k and w["mark"] == "ok"
                                    for b in w["boundary_ms"]]) for k in ("A", "T1", "T4")},
                pump_ms={k: ms([b for w in res["windows"] if w["arm"] == k and w["mark"] == "ok"
                                for b in w.get("pump_ms", [])]) for k in ("A", "T1", "T4")},
                launch_profile=profile_summary(res.get("launch_profile") or []),
                export_ms={k: ms(v_) for k, v_ in other.items() if k != "gbps"}, d2h_gbps_rank=ms(other["gbps"]),
                windows=[(w["arm"], w["round"], w["mark"], (w.get("gate") or {}).get("outside_pct"),
                          (w.get("gate") or {}).get("waited")) for w in res["windows"]])


def profile_summary(rows: list) -> dict | None:
    """The launch profile over the ranks: per unit kind and point (boundary / pump), the median over ranks of each
    rank's median index-tensor and region-call times (ms), the views' main-thread time, the allocator's counters."""
    rows = [r for r in rows if r and not r.get("skipped")]
    if not rows:
        return None
    out = {}
    for point in ("boundary", "pump"):
        for kind in ("pages", "rings", "kda"):
            for k in ("index_ms", "call_ms"):
                v = [r[point][kind][k] for r in rows if kind in r.get(point, {})]
                if v:
                    out[f"{point}_{kind}_{k}"] = round(statistics.median(v), 3)
        v = [r[point].get("views_ms") for r in rows if r.get(point, {}).get("views_ms") is not None]
        out[f"{point}_views_ms"] = round(statistics.median(v), 3) if v else None
    out["alloc_rank0"] = dict(before=rows[0].get("alloc_before"), after=rows[0].get("alloc_after"))
    return out


def drops_layout(x, cp: int) -> dict:
    """Plan 37: the probe's records on the prefill pool's profile, kind -> (n, first logical page): M the mean record
    (P_MEAN_N: 6 pages per rank, one wave), K the largest one-wave record (2 x u pages per rank: the u page units a
    wave holds at EXPORT_CAP beside the rings and KDA state), W the smallest 2-wave one (2 x (u + 1) pages per rank);
    each starts on a CP stripe and none touches the [0, 192) pages the P step reads (it writes page 191)."""
    from merlin.serving.glm5_flash.service import pd_xfer

    unit, tail = x.rec.export_unit_bytes()
    u, pg = (pd_xfer.EXPORT_CAP - tail) // unit, pd_xfer.PAGE
    return {"M": (P_MEAN_N, P_REC_PAGE), "K": (2 * u * cp * pg - 2, P_CAP_PAGE), "W": (2 * (u + 1) * cp * pg - 2,
                                                                                      D_W_PAGE)}


def area_ranges(g, npages: int) -> list:
    """Plan 37: a record slice's payload areas in the digest's order: (name, offset in the slice, bytes)."""
    return [("pages", g.pages_off, npages * g.page_bytes), ("rings", g.ring_off, g.ring_bytes),
            ("conv", g.conv_off, g.conv_bytes), ("ssm", g.ssm_off, g.ssm_bytes)]


def wave_ranges(g, units) -> list:
    """Plan 37: one export wave's areas of the slice, as area_ranges: its page units (contiguous), the rings, the KDA
    state."""
    pg = [u for u in units if u[0] == "pages"]
    out = [("pages", g.page_off(pg[0][1]), (pg[-1][2] - pg[0][1]) * g.page_bytes)] if pg else []
    if any(u[0] == "rings" for u in units):
        out.append(("rings", g.ring_off, g.ring_bytes))
    if any(u[0] == "kda" for u in units):
        out += [("conv", g.conv_off, g.conv_bytes), ("ssm", g.ssm_off, g.ssm_bytes)]
    return out


def where(g, off: int) -> dict:
    """Plan 37: a slice offset as its place in the record: a page (its index in the slice, its GATHER_PAGES unit, the
    layer, a latent or pooled-key row), the rings (layer), the KDA state (conv / ssm layer, the ssm's export group)."""
    from merlin.serving.glm5_flash.service import pd_xfer

    if off >= g.pages_off:
        j, r = divmod(off - g.pages_off, g.page_bytes)
        i, el = divmod(r // 2, g.layer_elems)
        part, row = ("latent", el // g.lat_d) if el < g.lat_elems else ("pooled_key", (el - g.lat_elems) // g.pk_d)
        return dict(off=off, area="pages", page=j, unit=j // pd_xfer.GATHER_PAGES, layer=i, part=part, row=row)
    if off >= g.ssm_off:
        layer = (off - g.ssm_off) // 4 // g.ssm_elems
        return dict(off=off, area="kda_ssm", layer=layer, group=layer // max(1, g.kda_group))
    if off >= g.conv_off:
        return dict(off=off, area="kda_conv", layer=(off - g.conv_off) // 2 // g.conv_elems)
    if off >= g.ring_off:
        return dict(off=off, area="rings", layer=(off - g.ring_off) // 2 // (2 * g.ring_n * g.ring_d))
    return dict(off=off, area="header")


def byte_diff(ua, a0: int, ub, b0: int, n: int, chunk: int = D_CHUNK) -> tuple:
    """Plan 37: (differing bytes, the first one's index, how many of them hold the probe's scribble 0xA5 in ua: never
    written) of ua[a0:a0 + n] against ub[b0:b0 + n] (uint8 tensors), chunk by chunk (an equal chunk costs one
    comparison)."""
    import torch

    nd, first, a5 = 0, None, 0
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        p, q = ua[a0 + s:a0 + s + m], ub[b0 + s:b0 + s + m]
        if torch.equal(p, q):
            continue
        ne = p != q
        nd += int(ne.sum())
        a5 += int((p[ne] == 0xA5).sum())
        if first is None:
            first = s + int(torch.argmax(ne.to(torch.uint8)))
    return nd, first, a5


def slice_diff(g, npages: int, ua, off: int, ub, ref_off: int = 0, ranges=None) -> dict:
    """Plan 37: the slice at `off` of ua against the reference slice at ref_off of ub over its payload areas (or the
    given area_ranges-style ranges): differing bytes in all and per area (and how many hold the scribble), each area's
    and the slice's first differing place (`where`), 16 bytes of both from there (hex)."""
    out, first = dict(n_diff=0, n_scribble=0, areas={}), None
    for name, o, n in ranges or area_ranges(g, npages):
        nd, f, a5 = byte_diff(ua, off + o, ub, ref_off + o, n)
        if nd:
            out["areas"][name] = dict(n_diff=nd, n_scribble=a5, first=where(g, o + f))
            out["n_diff"] += nd
            out["n_scribble"] += a5
            first = o + f if first is None else min(first, o + f)
    out["first"] = None if first is None else where(g, first)
    if first is not None:
        out["sample"] = dict(export=bytes(ua[off + first:off + first + 16].tolist()).hex(),
                             ref=bytes(ub[ref_off + first:ref_off + first + 16].tolist()).hex())
    return out


def page_identity(ua, a0: int, ub, b0: int, npages: int, page_bytes: int) -> dict:
    """Plan 37: an exported page (ua[a0:a0 + page_bytes]) against every page of the reference's page area (from b0):
    the first reference page it equals (another one: the gather read the wrong page; None: none), and whether it is all
    zeros or all the scribble (never written)."""
    import torch

    p = ua[a0:a0 + page_bytes]
    same = next((j for j in range(npages) if torch.equal(p, ub[b0 + j * page_bytes:b0 + (j + 1) * page_bytes])), None)
    return dict(same_as_ref_page=same, zero=bool((p == 0).all()), scribble=bool((p == 0xA5).all()))


def mismatch_verdict(fail: list, export: bytes, ref: bytes, retaken: bytes, reread: bytes) -> str:
    """Plan 37: a mismatching record's verdict from its digests: the export as first read, the first reference, the
    reference taken again right after (the same state, blocking export) and the export's slice read again after that.
    The re-read equal to the reference: the copy landed late (host / device ordering); the re-taken reference equal to
    the export: the first reference was wrong (a probe artifact); equal to the first reference: the export was wrong;
    neither: the state changed."""
    if "digest" not in fail:
        return "header only (payload equal)"
    if reread == ref:
        return "export landed late"
    if retaken == export:
        return "reference wrong"
    return "export wrong" if retaken == ref else "state changed"


def p_drops(a, c, layout: dict | None = None, rounds: int = D_ROUNDS, arms=D_ARMS) -> dict | None:
    """Plan 37's device probe (module docstring, "pdrop"), every rank in lockstep through the served RankXfer (outside a
    scheduler, as p_timed), in two arms of `rounds` rounds each, the same records, P steps and events in both: "control"
    launches nothing ahead (no drop: each record launched at its event, plan 31 step 2's path), then "drop" forces every
    drop site of a launched-ahead wave on every rank of every DP group, with a full-width served P step (P_STEP: the
    profile's TP8 / EP32 collectives) in flight where the served loop has one:
      S1 (cancel) a mean record launched ahead at a pump leaves `ready`: the next pump's `_prelaunch` drops it;
      S2 (event) a mean record (M2) launched ahead; then the event of a cap-size record (K2: never launched ahead, it
         does not fit beside it) needs its room: `_reap(room)` drops M2, whose own event (after K2's copy is joined)
         launches it again;
      S4 (pump) a 2-wave record's (W3) event launches its wave 0; once that copy landed, the next step's pump launches a
         cap-size record (K3) ahead (it fits alone), then W3's wave 1 needs its room: `_reap(room)` drops K3, its
         gathers queued behind the step's tail regions; K3's own event launches it again;
      S3 (drain) a mean record (M4) launched ahead, then `drain` (the bench's phase stop); its own event launches it.
    Every record a rank exports (K2, M2, W3, K3, M4) is checked against the blocking export (plan 12's Exporter) of the
    same state, taken before the arms and kept: its TAIL, its rid and the blake2b of its slice (scribbled 0xA5 first).
    For a mismatch (`check`): the failing conditions, the differing bytes against the reference (in all, per area, the
    first one's place: `slice_diff`), the reference taken again at once and the slice read again after it
    (`mismatch_verdict`). W3's waves are compared apart: wave 1 once its copy landed (before W3's wave 2 and its join)
    and again at the end, wave 2 (with the rings and KDA state) at the end. A phase whose extents reuse an earlier
    phase's space starts after every rank checked that phase (a P step's collectives, or `c.gather` as a barrier):
    without it (j97, j99) a faster rank's 0xA5 fill of its W3 / K3 slice landed on a slower rank's M2 / K2 / W3 slice
    before its check. -> on rank 0 `drops_summary`; None elsewhere. layout: kind -> (n, first logical page) (None:
    `drops_layout`); c.gather: every rank's value in rank order (worker.replica_gather)."""
    import types

    from merlin.serving.glm5_flash.service import pd_xfer
    from merlin.serving.glm5_flash.service.pd_handoff import Slice
    from merlin.serving.glm5_flash.service.scheduler import PrefillChunk

    e, eng, rank, log, perf = c.ecfg, c.eng, c.rank, c.log, time.perf_counter
    g, tp = rank // e.tp, e.tp
    x = pd_xfer.RankXfer(eng, e, rank, log, arenas=getattr(c, "arenas", None))
    x.stream(types.SimpleNamespace(role="prefill", dp=e.dp, apply_events=lambda ev: None, ready={}))
    if not hasattr(x.rec, "x"):  # (every rank alike)
        return dict(verdict=None, skipped="the CPU stub: no device record") if rank == 0 else None
    X_, C_ = P_STEP
    items = [PrefillChunk(0, C_ - X_, [(1000 + 7919 * i) % 150000 for i in range(X_)]) for _ in range(e.pgroups)]
    kinds = layout or drops_layout(x, x.cp)
    geom, G = pd_xfer.geometry_of(eng, e), x.rec.x.geom
    sb = {k: pd_xfer.slice_bytes(geom, n) for k, (n, _) in kinds.items()}
    plan = {k: x.export_plan(n) for k, (n, _) in kinds.items()}
    assert plan["M"][0] == plan["K"][0] == 1 and plan["W"][0] == 2, plan
    pages = int(e.arena_tokens) // pd_xfer.PAGE * x.cp  # (a group's logical arena pages)
    assert all(p % x.cp == 0 and p + -(-n // pd_xfer.PAGE) <= pages for n, p in kinds.values()), (kinds, pages)
    nodes = [int(v) for v in a.nodes.split(",")]
    region = tp * max(sb["K"] + sb["M"], sb["W"])  # (a group's extents at once: each phase's, checked before the next)

    def ext(gg: int, k: str, at: int = 0) -> dict:  # group gg's record of kind k: its node's arena, after its mates'
        ka = nodes[gg] % len(x.arenas)
        mates = [h for h in range(e.dp) if nodes[h] % len(x.arenas) == ka]
        assert len(mates) * region <= x.arenas[ka].size, ("arena too small", len(mates), region, x.arenas[ka].size)
        return pd_xfer.Extent(ka, mates.index(gg) * region + at, sb[k], tp).to_dict()

    def rec(r: int, gg: int, k: str):
        n, p = kinds[k]
        return types.SimpleNamespace(rid=r, group=gg, slot=e.slots - 1, base=p * pd_xfer.PAGE, pre=n)

    npg = {k: len(x.rec.pages(rec(1, g, k).base, rec(1, g, k).pre)) for k in kinds}  # (this rank's pages of each)
    def retake(k: str) -> bytes:  # the blocking export of kind k's state now, into a private record: its digest
        tmp = pd_xfer.Arena.create(sb[k], "glm_pd_pdrop_retake")
        try:
            return x.rec.write(tmp, 0, sb[k], rec(1, g, k), True)
        finally:
            tmp.close()

    refs = {}  # kind -> (its reference: the blocking export of its state on this rank, kept for byte diffs; digest)
    for k in kinds:
        ref = pd_xfer.Arena.create(sb[k], "glm_pd_pdrop_ref")
        refs[k] = (ref, x.rec.write(ref, 0, sb[k], rec(1, g, k), True))
    ref_twice = {k: retake(k) == refs[k][1] for k in kinds}  # (the blocking export is repeatable: taken again at once)
    wr = [wave_ranges(G, u) for u in x.rec.export_units(rec(1, g, "W"), *plan["W"])[1]]  # (W's areas per wave)
    rid, kind_of, phase_of, checks, bad, waves, rows = [1000], {}, {}, [], [], [], []
    keys = ["export_ahead_dropped", "export_drop_wait_s"] + [f"export_drop_{s}{u}" for s in pd_xfer.DROP_SITES
                                                             for u in ("", "_s")]

    def new(k: str, phase: str) -> dict:  # one record of kind k per DP group
        out = {}
        for gg in range(e.dp):
            rid[0] += 1
            out[gg], kind_of[rid[0]], phase_of[rid[0]] = rec(rid[0], gg, k), k, phase
        return out

    def ready(*recs) -> None:  # the prefilled requests waiting for their events (PrefillScheduler.ready)
        x.sched.ready = {s.rid: s for r in recs for s in r.values()}

    def event(recs: dict, at: int = 0) -> dict:  # every rank applies every group's "pd_export" (the group's ranks work)
        xs = {gg: ext(gg, kind_of[s.rid], at) for gg, s in recs.items()}
        ar, off = x._slice(xs[g])
        ar.u8()[off:off + xs[g]["slice_bytes"]].fill_(0xA5)  # (this rank's slice: a record not written fails)
        for gg, s in recs.items():
            x.sched.ready.pop(s.rid, None)
            x._export_begin(s, xs[gg], None)
        return xs

    def step(fn=None) -> float:  # a served P step with the pump (or fn) at its pump point -> that point's seconds
        h = eng.prefill_launch(items)
        t0 = perf()
        (fn or (lambda: x.pump(True)))()
        dt = perf() - t0
        eng.collect(h)
        return dt

    def dig(ar, off: int, k: str) -> bytes:  # the digest of this rank's slice at off as a record of kind k
        return pd_xfer.digest(Slice(ar, off, G).area_bytes(npg[k]))

    def check(recs: dict, xs: dict, arm: str, rd: int) -> None:
        while x.flight:  # (every copy joined: its outputs freed on the main thread)
            x._join()
        s = recs[g]
        k, (ref, want) = kind_of[s.rid], refs[kind_of[s.rid]]
        ar, off = x._slice(xs[g])
        d = dig(ar, off, k)
        fail = [n for n, ok in (("tail", ar.get(off + pd_xfer.C_TAIL) == 1), ("rid", ar.get(off + pd_xfer.H_RID) ==
                                                                               s.rid), ("digest", d == want)) if not ok]
        checks.append((arm, s.rid, not fail))
        if not fail:
            return
        m = dict(arm=arm, round=rd, phase=phase_of[s.rid], rid=s.rid, kind=k, rank=rank, group=g, t=x.t, fail=fail)
        m.update(slice_diff(G, npg[k], ar.u8(), off, ref.u8()))
        if (m["first"] or {}).get("area") == "pages":  # (its first differing page: another page, zeros, unwritten?)
            m["page"] = page_identity(ar.u8(), off + G.page_off(m["first"]["page"]), ref.u8(), G.pages_off, npg[k],
                                      G.page_bytes)
        d2 = retake(k)  # (the reference again, now: the same state)
        d3 = dig(ar, off, k)  # (the export's slice read again, after the re-take)
        m.update(retaken_eq_export=d2 == d, retaken_eq_ref=d2 == want, reread_eq_first=d3 == d,
                 reread_eq_ref=d3 == want, verdict=mismatch_verdict(fail, d, want, d2, d3))
        bad.append(m)
        log(f"PDROP mismatch {json.dumps(m, default=str)}")

    def drops(fn) -> dict:  # this rank's drops during fn: counter deltas (and the pump point's seconds)
        b = {k: x.stats[k] for k in keys}
        t = fn()
        return dict({k: x.stats[k] - b[k] for k in keys}, pump_s=t if isinstance(t, float) else None)

    def wave_diff(xd: dict, w: int) -> dict:  # this rank's W slice against its reference, over wave w's areas
        ar, off = x._slice(xd)
        return slice_diff(G, npg["W"], ar.u8(), off, refs["W"][0].u8(), ranges=wr[w])

    if rank == 0:
        log(f"PDROP start {time.strftime('%H:%M:%S')}: arms {arms}, {rounds} rounds each, records {kinds}, "
            f"plans {plan}, slices {sb}")
    for arm in arms:
        ahead = arm == "drop"

        def offer(*recs) -> None:  # (the control arm launches nothing ahead: its pumps see no prefilled request)
            ready(*(recs if ahead else ()))

        for rd in range(rounds):
            row = dict(arm=arm, round=rd)
            m1 = new("M", "M1")  # S1
            offer(m1)
            step()  # (drop arm: m1 launched ahead, under the step's tail regions)
            ready()
            row["S1"] = drops(step)  # (drop arm: cancelled, dropped at this step's pump, the step in flight)
            m2, k2 = new("M", "M2"), new("K", "K2")  # S2
            offer(m2, k2)  # (drop arm: m2 first, launched ahead; then k2 does not fit beside it)
            step()
            row["S2_ahead"] = [m2[g].rid in x.early, k2[g].rid in x.early]
            xk2 = {}
            row["S2"] = drops(lambda: xk2.update(event(k2)))  # (drop arm: k2's event needs its room, m2 dropped)
            xm2 = event(m2, tp * sb["K"])  # (m2's own event, after k2's copy is joined: launched there)
            check(k2, xk2, arm, rd)
            check(m2, xm2, arm, rd)
            w3, k3 = new("W", "W3"), new("K", "K3")  # S4
            ready()
            c.gather(None)  # (j99: W3's extent reuses K2's and M2's space: every rank has checked them first)
            xw3 = event(w3)  # (its wave 1 at the event, wave 2 at the next pump)
            for f in list(x.flight):  # (wave 1's copy landed: the next pump's `_reap` joins it, so k3 fits)
                if f["fut"] is not None:
                    f["fut"].result(timeout=pd_xfer.IMPORT_WAIT_S)
            landed = wave_diff(xw3[g], 0)  # (W3's wave 1 as it landed, before its join and wave 2)
            offer(k3)
            row["S4"] = drops(step)  # (drop arm: k3 launched ahead at the pump, then w3's wave 2 needs its room)
            check(w3, xw3, arm, rd)
            waves.append(dict(arm=arm, round=rd, rid=w3[g].rid, rank=rank, wave1_landed=landed,
                              wave1_final=wave_diff(xw3[g], 0), wave2_final=wave_diff(xw3[g], 1)))
            c.gather(None)  # (j99: K3's extent reuses W3's space: every rank has checked W3 first)
            xk3 = event(k3)  # (k3's own event: launched there, in w3's checked space)
            check(k3, xk3, arm, rd)
            m4 = new("M", "M4")  # S3
            offer(m4)
            step()  # (drop arm: m4 launched ahead)
            row["S3"] = drops(x.drain)
            xm4 = event(m4)  # (m4's own event: launched there)
            check(m4, xm4, arm, rd)
            rows.append(row)
            if rank == 0:
                log(f"PDROP {arm} round {rd}: " + "; ".join(
                    f"{s} {k} {row[s][f'export_drop_{k}']} wait {1e3 * row[s][f'export_drop_{k}_s']:.3f} ms" for s, k in
                    (("S1", "cancel"), ("S2", "event"), ("S4", "pump"), ("S3", "drain")))
                    + f"; checks {checks[-5:]}")
    x.drain()
    ref_end = {k: retake(k) == refs[k][1] for k in kinds}  # (each kind's state at the end: as when first taken)
    for ref, _ in refs.values():
        ref.close()
    mine = dict(rank=rank, group=g, rounds=rows, checks=checks, bad=bad, waves=waves, ref_twice=ref_twice,
                ref_end=ref_end,
                stats={k: x.stats[k] for k in keys + ["exports", "export_waves", "export_ahead", "export_wait_s",
                                                      "export_join_s"]},
                log=[(r["rid"], kind_of.get(r["rid"]), r["waves"], round(1e3 * r["tail_s"], 2), r["ahead_s"] > 0)
                     for r in x.export_log])
    every = c.gather(mine)
    if x._pool is not None:
        x._pool.shutdown()
    if rank != 0:
        return None
    out = drops_summary(every, rounds, arms)
    out.update(kinds=kinds, plans=plan, slice_bytes=sb, wave_ranges=wr)
    log(f"PDROP end {time.strftime('%H:%M:%S')}: {json.dumps({k: out[k] for k in ('verdict', 'arms')}, default=str)}")
    return out


def drops_summary(rows: list, rounds: int, arms=D_ARMS) -> dict:
    """Plan 37: the probe's ranks (p_drops) -> per arm: per site its drops over every rank and round (expected: one per
    rank and round in the drop arm, none in the control arm, none at another site), the waits (ms) and the S1 / S4 pump
    points (ms); the records checked and the mismatches by phase, verdict, failing condition, first area and page
    identity, their differing and scribble bytes; W3's waves (dirty as landed / at the end); then every mismatch in
    full, the references that did not repeat at once or changed by the end, the served counters summed over the ranks
    (rank 0's are what the frontend's /state shows). Verdict PASS iff no record of either arm differs from the blocking
    export and every arm's drops are as planned on every rank in every round."""
    import collections

    def ms(xs):
        xs = sorted(xs)
        return dict(n=len(xs), median=round(statistics.median(xs), 3), p90=round(xs[int(0.9 * (len(xs) - 1))], 3),
                    max=round(xs[-1], 3)) if xs else None

    def ident(p: dict) -> str:  # (a mismatching page: `page_identity`)
        return ("other ref page" if p.get("same_as_ref_page") is not None else "zeros" if p.get("zero") else
                "scribble (unwritten)" if p.get("scribble") else "no ref page")

    sites, ok = {"S1": "cancel", "S2": "event", "S4": "pump", "S3": "drain"}, bool(rows)
    bad = sorted((m for row in rows for m in row["bad"]),
                 key=lambda m: (arms.index(m["arm"]), m["round"], m["rid"], m["rank"]))
    out = dict(arms={}, mismatches=bad)
    for arm in arms:
        rr, st = [r for row in rows for r in row["rounds"] if r["arm"] == arm], {}
        for site, key in sites.items():
            got = [r[site] for r in rr]
            st[site] = dict(site=key, drops=sum(d[f"export_drop_{key}"] for d in got),
                            expected=len(rows) * rounds if arm == "drop" else 0,
                            other_sites=sum(d[k] for d in got for k in d if k.startswith("export_drop_") and not
                                            k.endswith("_s") and k != f"export_drop_{key}"),
                            wait_ms=ms([1e3 * d[f"export_drop_{key}_s"] for d in got if d[f"export_drop_{key}"]]),
                            pump_ms=ms([1e3 * d["pump_s"] for d in got if d.get("pump_s") is not None]))
        mm = [m for m in bad if m["arm"] == arm]
        n = sum(1 for row in rows for ck in row["checks"] if ck[0] == arm)
        wv = [w for row in rows for w in row["waves"] if w["arm"] == arm]
        forced = all(v["drops"] == v["expected"] and not v["other_sites"] for v in st.values())
        ahead = all(r["S2_ahead"] == ([True, False] if arm == "drop" else [False, False]) for r in rr)
        out["arms"][arm] = dict(
            records=n, expected=len(rows) * rounds * 5, mismatches=len(mm),
            by_phase=dict(collections.Counter(m["phase"] for m in mm)),
            by_verdict=dict(collections.Counter(m["verdict"] for m in mm)),
            by_fail=dict(collections.Counter("+".join(m["fail"]) for m in mm)),
            by_first_area=dict(collections.Counter(str((m.get("first") or {}).get("area")) for m in mm)),
            by_page_identity=dict(collections.Counter(ident(m["page"]) for m in mm if m.get("page"))),
            scribble_bytes=sum(m.get("n_scribble", 0) for m in mm),
            differing_bytes=sum(m.get("n_diff", 0) for m in mm),
            ranks=sorted({m["rank"] for m in mm}),
            w3_waves=dict(records=len(wv), **{f"{k}_dirty": sum(1 for w in wv if w[k]["n_diff"]) for k in (
                "wave1_landed", "wave1_final", "wave2_final")}),
            sites=st, forced=forced, s2_ahead_as_planned=ahead)
        ok = ok and not mm and forced and ahead and n == len(rows) * rounds * 5
    out.update(verdict="PASS" if ok else "FAIL",
               references=dict(not_repeatable=[(row["rank"], k) for row in rows for k, v in row["ref_twice"].items()
                                               if not v],
                               changed_by_the_end=[(row["rank"], k) for row in rows for k, v in row["ref_end"].items()
                                                   if not v]),
               w3_waves_dirty=[w for row in rows for w in row["waves"]
                               if any(w[k]["n_diff"] for k in ("wave1_landed", "wave1_final", "wave2_final"))],
               totals={k: round(sum(row["stats"][k] for row in rows), 6) for k in rows[0]["stats"]},
               rank0=rows[0]["stats"],
               wait_ms_per_rank={row["rank"]: {s: [round(1e3 * r[s][f"export_drop_{k}_s"], 3) for r in row["rounds"]
                                                   if r["arm"] == "drop"] for s, k in sites.items()} for row in rows},
               export_log_rank0=rows[0]["log"])
    return out


def run_phase(ph: dict, c, B) -> None:
    """One phase on every rank: a fresh scheduler as worker.serve builds it, its serve_spec loop until rank 0's stop."""
    from merlin.serving.glm5_flash.service import pd_sched, pd_xfer, selftest, selftest_pd
    from merlin.serving.glm5_flash.service import settings as S
    from merlin.serving.glm5_flash.service import worker as W
    from merlin.serving.glm5_flash.service.scheduler import arena_span

    role = {"p": "prefill", "d": "decode", "c": None}[ph["kind"]]
    pcfg = None if role == "decode" else S.prefix_config(c.ecfg, c.prof)
    if pcfg is not None and pcfg.get("host_bytes"):
        pcfg["page_bytes"], pcfg["snap_bytes"] = getattr(c.eng, "host_unit_bytes", lambda: (1 << 20, 1 << 20))()
    sched = pd_sched.scheduler_class(role)(
        c.ecfg, S.EOS_IDS, chunk=S.chunk(c.prof), max_rows=c.cap, warmed=c.warmed,
        on_admit=c.eng.on_admit if c.stub else None, wave_capacity=c.prof.wave_capacity(c.ecfg.pgroups, c.cap),
        spec=c.spec, continuous=c.prof.continuous, prefix=pcfg, coalesce=S.coalesce_config(c.prof),
        defer_steps=S.prefill_defer_steps(c.prof), xhalf=c.ecfg.prefill_xhalf)
    if role is not None:
        pd_xfer.attach_rank(sched, c.eng, c.ecfg, c.rank, c.log, on_selftest=lambda kind, text: selftest._exit(
            selftest.exit_code(selftest_pd.TEST, kind), c.log, True))
    for g, (slots, spans) in ph["reserve"].items():  # D never seats on P's slot or pages of this case's prompts
        sched.free[g] = [s for s in sched.free[g] if s not in slots]
        for lo, n in spans:
            hi = lo + arena_span(n, 64, int(c.ecfg.mtp_k), sched.gran)
            sched.space[g] = [r for x, y in sched.space[g] for r in ([x, min(y, lo)], [max(x, hi), y]) if r[1] > r[0]]
    if B:
        B.begin(ph, sched)
    fb0 = _fallback(c.eng)
    W.serve_spec(c.eng, sched, c.rank, B, c.log, c.cap)
    xf = getattr(getattr(sched, "pump", None), "__self__", None)
    if xf is not None:
        xf.drain()  # (plan 31: no export copy left running past the phase's stop)
    gc.unfreeze()  # (serve_spec freezes and disables gc for the life of a worker; a phase is shorter)
    gc.enable()
    new = fb0 is None and _fallback(c.eng) is not None  # (a KDA fallback fails this phase's verdicts)
    fbr = [r for r, x in enumerate(W.replica_gather(new)) if x]
    if B:
        B.end(ph, sched, fbr)


def timed(ph: dict, c, B) -> None:
    """The timed windows (module docstring) on every rank; rank 0 gates, times and records each window."""
    import dataclasses
    from collections import deque

    from merlin.serving.glm5_flash.service import pd_xfer
    from merlin.serving.glm5_flash.service import settings as S
    from merlin.serving.glm5_flash.service import worker as W

    e, perf = c.ecfg, time.perf_counter
    g = c.rank // e.tp
    x = pd_xfer.RankXfer(c.eng, e, c.rank, c.log)  # (the served pieces, outside a scheduler: its D-side state only)
    x.sched, x.stage, x.outs = NS(role="decode"), 0, deque()
    fresh = W.spec_full_plan(e, max(e.spec_rows), ph["C"], mode=S.MTP_ACCEPT)
    pipe = dataclasses.replace(fresh, spec=dict(fresh.spec, fresh=None))  # (fed on device from the one before)
    xd, rid = ph["ext"], 990
    if g == 0:  # group 0's ranks write the record once (rank t: slice t, from slot 1's state)
        a, off = x._slice(xd)
        x.rec.write(a, off, xd["slice_bytes"], NS(rid=rid, group=0, slot=1, base=0, pre=MEAN_N - 2), False)
    c.bar()
    si = NS(rid=rid, group=g, slot=e.slots - 1, base=0, pre=MEAN_N - 2)  # every group imports it into its slot 4
    total = x.import_pieces(si.pre)
    st = {"job": None}

    def piece():
        j = st["job"]
        if j is None or j["n"] >= total:
            if j is not None:
                x._import_end(j)  # (done after its last piece: nothing left)
            j = st["job"] = x._job(si, xd, total)
        t0 = perf()
        x._piece(j)
        j["n"] += 1
        return perf() - t0

    def window(arm, n):
        per, pcs = [], []
        h = c.eng.spec_launch(fresh)
        tl = perf()
        for _ in range(n):
            h2 = c.eng.spec_launch(pipe, h)
            if arm == "A" or (arm == "C" and g == 1):
                pcs.append(piece())
            c.eng.spec_read(h)
            tn = perf()
            per.append(tn - tl)
            tl, h = tn, h2
        c.eng.spec_read(h)
        return per, pcs

    if B:
        B.wait_until(ph["not_before"])
    c.bar()
    c.log("LOOPBACK timed: start")
    fb0 = _fallback(c.eng)
    gc.collect()
    gc.disable()  # (as worker.serve_spec while serving)
    window("A", 6)  # (first calls: untimed)
    c.bar()
    for arm in ORDER:
        gate = B.gate() if B else None  # (the other ranks idle at the barrier meanwhile)
        c.bar()
        s0 = B.hl.snap() if B else None
        per, pcs = window(arm, ph["iters"])
        if B:
            B.window(arm, per, pcs, s0, B.hl.snap(), gate)
        c.bar()
    gc.enable()
    if st["job"] is not None:
        x._import_end(st["job"])
    new = [r for r, v in enumerate(W.replica_gather(fb0 is None and _fallback(c.eng) is not None)) if v]
    stats = W.replica_gather({k: x.stats.get(k) for k in ("pieces", "import_wait_s", "import_copy_s")})
    if B:
        B.res["timed_kda_fallback"], B.res["timed_xfer"] = new, stats


def _ms(xs) -> dict | None:
    xs = sorted(1e3 * x for x in xs)
    if not xs:
        return None
    return dict(n=len(xs), median=round(statistics.median(xs), 2), p90=round(xs[int(0.9 * (len(xs) - 1))], 2),
                max=round(xs[-1], 2))


class Bench:
    """Rank 0: the script of phases, the router (worker.Leader's link: send / recv) and the results."""

    def __init__(self, a, c, startup: dict):
        from merlin.serving.glm5_flash.service import pd_handoff as H
        from merlin.serving.glm5_flash.service import pd_xfer

        self.a, self.c, self.out = a, c, Path(a.out)
        self.P = json.loads((Path(a.work) / "prompts.json").read_text())
        self.arenas = pd_xfer.arenas_from_env()
        self.allocs = [H.ExtentAllocator(ar.size) for ar in self.arenas]
        self.geom, self.tp = pd_xfer.geometry_of(c.eng, c.ecfg), c.ecfg.tp
        self.nodes = [int(x) for x in a.nodes.split(",")]
        self.res = dict(startup=startup, phases=[], repeat={}, steps=[], timed=[], gates=[])
        self.inbox, self.cur, self.rid, self.quiet_left = [], None, 0, a.quiet_wait_s
        self.hl = X.HostLoad()
        from merlin.serving.glm5_flash.service import worker as W

        orig, me = W.Leader.after_step, self

        def after_step(lead, plan, toks, t_launch, t_collect, t_ids):  # D phases: every spec iteration (drains, L5)
            if plan.kind == "spec" and me.cur is not None and me.cur["kind"] == "d":
                st, fresh = lead.sched.stats, plan.spec["fresh"] is not None
                me.res["steps"].append([me.cur["name"], fresh, t_launch, t_ids, st.imported, st.repack_drains,
                                        [list(s) for s in plan.spec["slots"]] if fresh else None])
            return orig(lead, plan, toks, t_launch, t_collect, t_ids)

        W.Leader.after_step = after_step

    # the Leader's link
    def send(self, m) -> None:
        reqs, k = self.cur["reqs"], m[0]
        if k == "tok":
            for rid, tok, fin in m[1]:
                reqs[rid]["toks"].append(int(tok))
                if fin is not None:
                    reqs[rid]["fin"] = fin
                for f in self.cur["hooks"].get(rid, ()):
                    f(reqs[rid])
        elif k == "freed":
            for rid in m[1]:
                if rid in reqs and reqs[rid]["fin"] is None:
                    reqs[rid]["fin"] = "cancelled"
        elif k == "cached":
            for rid, n, *_ in m[1]:
                reqs[rid]["cached"] = int(n)
        elif k == "pd_ready":
            for h in m[1]:
                self._extent(h)
        elif k == "pd_exported":
            for rid, ok in m[1]:
                reqs[rid]["fin"] = "exported" if ok else "lost"

    def recv(self, wait: float) -> list:
        end = time.monotonic() + wait
        while True:
            c = self.cur
            while not c["stopped"] and (c["i"] < 0 or all(r["fin"] is not None for r in c["batches"][c["i"]])):
                c["i"] += 1  # the next batch once every request of this one finished (P: exported)
                if c["i"] == len(c["batches"]):
                    self.inbox.append(("stop",))
                    c["stopped"] = True
                else:
                    self.inbox += [self._msg(r) for r in c["batches"][c["i"]]]
            if self.inbox or time.monotonic() >= end:
                out, self.inbox = self.inbox, []
                return out
            time.sleep(0.001)

    def _msg(self, r) -> tuple:
        if self.cur["kind"] == "d":
            return ("pd_import", r["rid"], r["ids"], r["mt"], True, r["h"], r["src"]["ext"].to_dict(digest=True),
                    r["g"])
        return ("add", r["rid"], r["ids"], r["mt"], True, None, None, r["g"])

    def _add(self, r, *extra) -> None:
        self.cur["batches"][self.cur["i"]].append(r)
        self.cur["reqs"][r["rid"]] = r
        self.inbox += [self._msg(r), *extra]

    def _extent(self, h) -> None:
        from merlin.serving.glm5_flash.service import pd_xfer
        from merlin.serving.glm5_flash.service.pd_sched import Handoff

        h = Handoff(*h)
        r, k = self.cur["reqs"][h.rid], self.nodes[h.group] % len(self.arenas)  # P's node's arena
        sb = pd_xfer.slice_bytes(self.geom, h.n)
        off = self.allocs[k].alloc(sb * self.tp)
        assert off is not None, ("hand-off arena full", k, sb * self.tp)
        r["h"], r["ext"] = tuple(h), pd_xfer.Extent(k, off, sb, self.tp)
        for v in self._views(r, pd_xfer.H_DIGEST_D):
            v[:] = bytes(pd_xfer.DIGEST)  # (no stale readback digest of an earlier extent here)
        self.inbox.append(("pd_export", h.rid, r["ext"].to_dict(digest=True)))

    # phases
    def _req(self, name, g, mt, rid=None, **kw) -> dict:
        if rid is None:
            self.rid += 1
            rid = self.rid
        return dict(rid=rid, name=name, ids=self.P[name], g=g, mt=mt, toks=[], fin=None, cached=None, **kw)

    def _phase(self, kind, name, batches, reserve=None, hooks=None) -> dict:
        self.cur = dict(kind=kind, name=name, batches=batches, reqs={r["rid"]: r for b in batches for r in b}, i=-1,
                        stopped=False, hooks=hooks or {}, t0=time.time())
        self.c.log(f"LOOPBACK {kind} {name}: {sum(map(len, batches))} request(s)")
        return dict(kind=kind, name=name, reserve=reserve or {})

    def begin(self, ph, sched) -> None:
        self.cur["start"] = ([sorted(f) for f in sched.free], [[list(r) for r in sp] for sp in sched.space])

    def end(self, ph, sched, fbr) -> None:
        cur, keep = self.cur, ("rid", "name", "g", "src_g", "mt", "toks", "fin", "cached", "h")
        x = getattr(sched, "load", None) or getattr(sched, "export", None)
        self.res["phases"].append(dict(
            name=cur["name"], kind=cur["kind"], seconds=round(time.time() - cur["t0"], 2), start=cur["start"],
            end=([sorted(f) for f in sched.free], [[list(r) for r in sp] for sp in sched.space]),
            reqs={str(r["rid"]): {k: r.get(k) for k in keep} for r in cur["reqs"].values()},
            stats={k: getattr(sched.stats, k, None) for k in ("imported", "import_drains", "repack_drains",
                                                             "cancelled", "handed_off", "spec_iterations")},
            xfer=x.__self__.stats if hasattr(x, "__self__") else None, digests=cur.get("digests"), kda_fallback=fbr))
        self.save()

    def run(self, kind, name, items, reserve=None, hooks=None):
        """P / C: batches of (prompt, group, max_tokens) -> {(prompt, group): request}."""
        batches = [[self._req(n, g, mt) for n, g, mt in b] for b in items]
        yield self._phase(kind, name, batches, reserve, hooks)
        return {(r["name"], r["g"]): r for b in batches for r in b}

    def decode(self, name, items, recs=(), hooks=None):
        """D: batches of (P's request, D group, max_tokens); recs: P's requests whose slots / pages D must not take."""
        from merlin.serving.glm5_flash.service import pd_xfer

        reserve = {}
        for p in recs:
            slots, spans = reserve.setdefault(p["g"], ([], []))
            slots.append(p["h"][2])
            spans.append((p["h"][3], len(p["ids"])))
        batches = [[self._req(p["name"], g, mt, p["rid"], h=p["h"], src=p, src_g=p["g"]) for p, g, mt in b]
                   for b in items]
        zero = bytes(pd_xfer.DIGEST)
        for r in (r for b in batches for r in b):
            for v in self._views(r["src"], pd_xfer.H_DIGEST_D):
                v[:] = zero  # (D's readback digests of this phase, none stale)
        self.cur = None
        yield self._phase("d", name, batches, reserve, hooks)
        dig = {}
        for r in (r for b in batches for r in b):
            p, d = ([bytes(v).hex() for v in self._views(r["src"], o)]
                    for o in (pd_xfer.H_DIGEST_P, pd_xfer.H_DIGEST_D))
            imported = all(x != zero.hex() for x in d)
            r["src"]["read"] = r["src"].get("read") or imported
            dig[str(r["rid"])] = dict(imported=imported, equal=p == d, p=p)
        self.res["phases"][-1]["digests"] = dig
        self.save()

    def _views(self, p, field):
        from merlin.serving.glm5_flash.service import pd_xfer

        e = p["ext"]
        return [self.arenas[e.arena].bytes_view(e.slice_off(t) + field, pd_xfer.DIGEST) for t in range(e.ranks)]

    def release(self, recs) -> None:
        """Free the records' extents (every slice complete, and DONE where read: pd_xfer.extent_quiet)."""
        from merlin.serving.glm5_flash.service import pd_xfer

        for p in recs.values():
            e = p.pop("ext", None)
            if e is not None:
                if not pd_xfer.extent_quiet(self.arenas[e.arena], e, p["rid"], True, bool(p.get("read"))):
                    self.res.setdefault("unquiet", []).append(p["rid"])
                self.allocs[e.arena].free(e.offset)

    def repeat(self, case, recs):
        """The same prompts prefilled again on the same groups (fresh scheduler: same slots and pages): P's record
        digests run to run (plan 19)."""
        again = yield from self.run("p", case + "_again", [[(n, g, p["mt"]) for (n, g), p in recs.items()]])
        self.res["repeat"][case] = {f"{n}@{g}": [x == y for x, y in zip(self._pdig(p), self._pdig(again[n, g]))]
                                    for (n, g), p in recs.items()}
        self.release(again)

    def _pdig(self, p):
        from merlin.serving.glm5_flash.service import pd_xfer

        return [bytes(v).hex() for v in self._views(p, pd_xfer.H_DIGEST_P)]

    def script(self):
        """Rank 0's phases (module docstring), each yielded to every rank."""
        from merlin.serving.glm5_flash.service import pd_xfer

        for case, turns, mt, twice in CASES:
            recs = yield from self.run("p", case, [[(n, g, mt) for g in GROUPS] for n in turns])
            if twice and self.a.repeats:
                yield from self.repeat(case, recs)
            for perm, dst in PERMS.items():
                yield from self.decode(f"{case}_{perm}", [[(recs[n, g], dst[g], mt) for g in GROUPS] for n in turns],
                                       recs.values())
            yield from self.run("c", case + "_C", [[(n, g, mt) for g in GROUPS] for n in turns])
            self.release(recs)
        recs = yield from self.run("p", "L4", [[("v400k", 1, 16)]])
        if self.a.repeats:
            yield from self.repeat("L4", recs)
        yield from self.decode("L4", [[(recs["v400k", 1], 3, 16)]])
        yield from self.run("c", "L4_C", [[("v400k", 3, 16)]])
        self.release(recs)
        # L5: records of groups 1-3 into group 0 (the first ends first), then group 0's record into group 1
        recs = yield from self.run("p", "L5", [[("short", g, 48) for g in GROUPS]])
        r1, r2, r3, r4 = (recs["short", g] for g in (1, 2, 3, 0))
        mark = {}

        def l5(r):
            if r["fin"] is not None and not mark:
                mark["at"] = len(self.res["steps"])
                self._add(self._req("short", 1, 16, r4["rid"], h=r4["h"], src=r4, src_g=0))

        yield from self.decode("L5", [[(r1, 0, 8), (r2, 0, 48), (r3, 0, 48)]], hooks={r1["rid"]: [l5]})
        self.res["L5"] = mark
        self.release(recs)
        # L6: A decodes, C (max_tokens 1); B imported and cancelled in one batch while A's iterations run; A cancelled
        recs = yield from self.run("p", "L6", [[("short", g, 64) for g in (0, 1, 2)]])
        A, Bq, C = (recs["short", g] for g in (0, 1, 2))
        sent = set()

        def l6(r):
            if len(r["toks"]) >= 4 and "B" not in sent:
                sent.add("B")
                self._add(self._req("short", 0, 64, Bq["rid"], h=Bq["h"], src=Bq, src_g=1), ("cancel", Bq["rid"]))
            if len(r["toks"]) >= 24 and "A" not in sent and r["fin"] is None:
                sent.add("A")
                self.inbox.append(("cancel", A["rid"]))

        yield from self.decode("L6", [[(A, 0, 64), (C, 0, 1)]], hooks={A["rid"]: [l6]})
        self.release(recs)
        self.res["L6_alloc"] = [[al.free_bytes(), al.capacity * al.unit] for al in self.allocs]
        yield from self.timed_phase()
        # L7: one record byte flipped before its import (TP rank 1's slice, inside its page area: the record's page 1;
        # rank 0, the leader, is not the one that finds it): every rank must exit 123
        recs = yield from self.run("p", "L7", [[("short", 0, 8)]])
        e = recs["short", 0]["ext"]
        at = e.slice_off(1) + 1000 + (pd_xfer.record_geometry(self.geom).pages_off if self.geom["kind"] == "device"
                                      else pd_xfer.HEADER)
        self.arenas[e.arena].bytes_view(at, 1)[0] ^= 0x01
        self.res["L7_started"], self.res["L7_flip"] = time.time(), dict(slice=1, offset=at - e.slice_off(1))
        self.save()
        yield from self.decode("L7", [[(recs["short", 0], 0, 8)]])
        self.res["L7_survived"] = True  # (not reached when the pool exits 123)

    # timed
    def timed_phase(self):
        if not self.a.timed_not_before:
            return
        from merlin.serving.glm5_flash.service import pd_xfer

        sb, e = pd_xfer.slice_bytes(self.geom, MEAN_N - 2), self.c.ecfg
        k = self.nodes[0] % len(self.arenas)  # (group 0's node: it writes the record)
        ext = pd_xfer.Extent(k, self.allocs[k].alloc(sb * self.tp), sb, self.tp).to_dict()
        self.cur = None
        yield dict(kind="timed", not_before=self.a.timed_not_before, ext=ext, iters=self.a.iters,
                   C=e.bucket(e.spec_buckets, MEAN_N))
        self.allocs[ext["arena"]].free(ext["offset"])
        time.sleep(2.0)  # (a sampler interval after the last window: its covering samples)
        X.job4_marks(self.res["timed"], self.out / "outside.jsonl")  # (the covering reading: reported only)
        for w in self.res["timed"]:
            o = (w.get("gate") or {}).get("outside_pct")
            w["mark"] = "NOT_COMPUTABLE" if o is None else "ok" if o <= 100.0 else "INVALID"  # (the gate governs)
            if self.res.get("timed_kda_fallback"):
                w["mark"], w["why"] = "INVALID", "KDA import fell back to r_kda_scatter"
        self.res["timed_summary"] = self.timed_summary()
        self.save()

    def wait_until(self, t: float) -> None:
        while time.time() < t:
            self.c.log(f"LOOPBACK timed: {t - time.time():.0f} s to the window")
            time.sleep(min(60.0, max(0.0, t - time.time())))

    def gate(self) -> dict:
        """Plan 12's job-4 gate (every other rank idle at the barrier): the outside load over the last 2 whole 1 s
        sampler intervals since the ranks went idle; while > 100% of one CPU, wait 10 s (quiet_wait_s in all, then the
        window runs and its gate sample says so). -> the gate sample."""
        t_idle, waited = time.time(), 0.0
        while True:
            w = X.quiet_idle(self.out / "outside.jsonl", t_idle, 2)
            if w is None:
                if time.time() - t_idle > 30.0:
                    w = dict(mark="NOT_COMPUTABLE", why="no sampler rows since the ranks went idle")
                    break
                time.sleep(0.1)
                continue
            o = w.get("outside_pct")
            if o is None or o <= 100.0 or self.quiet_left <= 0:
                break
            self.c.log(f"quiet gate: outside {o}% with the job idle, cap {w.get('cap_busy_pct')}%: wait 10 s")
            time.sleep(10.0)
            waited += 10.0
            self.quiet_left -= 10.0
        self.res["gates"].append(waited)
        return dict(waited=waited, **{x: w.get(x) for x in ("t0", "t1", "outside_pct", "cap_busy_pct", "mark")})

    def window(self, arm, per, pcs, s0, s1, gate) -> None:
        load = self.hl.window(s0, s1)  # (the window-boundary reading: reported only)
        self.res["timed"].append(dict(arm=arm, t0=s0["t"], t1=s1["t"], gate=gate, mark=None, load=load,
                                      period_ms=[round(1e3 * v, 3) for v in per],
                                      piece_ms=[round(1e3 * v, 3) for v in pcs]))

    def timed_summary(self) -> dict:
        """Each window's median iteration period (after its first 2: the fresh launch and its successor), the arms'
        means over the valid windows, and the line on their difference."""
        def med(w):
            return statistics.median(w["period_ms"][2:] or w["period_ms"])

        def arm(ws, a):
            v = [med(w) for w in ws if w["arm"] == a]
            return round(statistics.mean(v), 3) if v else None

        ws = self.res["timed"]
        ok = [w for w in ws if w.get("mark") == "ok"]
        a, b, cg = arm(ok, "A"), arm(ok, "B"), arm(ok, "C")
        d = None if a is None or b is None else round(a - b, 3)
        pct = None if d is None else round(100.0 * d / b, 2)
        pcs = [v / 1e3 for w in ws if w["arm"] == "A" for v in w["piece_ms"]]  # (_ms takes seconds)
        return dict(windows=len(ws), valid=len(ok), iter_A_ms=a, iter_B_ms=b, inflation_ms=d, inflation_pct=pct,
                    line=dict(ms=INFL_LINE[0], pct=INFL_LINE[1]),
                    verdict=None if d is None else "PASS" if d <= INFL_LINE[0] and pct <= INFL_LINE[1] else "FAIL",
                    one_group=dict(iter_C_ms=cg, inflation_ms=None if cg is None or b is None else round(cg - b, 3)),
                    all_windows=dict(iter_A_ms=arm(ws, "A"), iter_B_ms=arm(ws, "B"), iter_C_ms=arm(ws, "C")),
                    piece_host_ms=_ms(pcs), window_ms=[(w["arm"], round(med(w), 3)) for w in ws])

    def drains(self) -> dict:
        """Information for the sim: D's spec iterations by kind (steady: pipelined, read to read; fresh after a seat /
        a repack drain: launch to read) and the host gap before each fresh launch (the seat's import, or the drain)."""
        k = dict(steady=[], fresh_import=[], fresh_repack=[], fresh_other=[], gap_import=[], gap_repack=[])
        for prev, s in zip(self.res["steps"], self.res["steps"][1:]):
            if prev[0] != s[0]:
                continue
            if not s[1]:
                k["steady"].append(s[3] - prev[3])
                continue
            why = "import" if s[4] > prev[4] else "repack" if s[5] > prev[5] else "other"
            k[f"fresh_{why}"].append(s[3] - s[2])
            if why != "other":
                k[f"gap_{why}"].append(s[2] - prev[3])
        return {n: _ms(v) for n, v in k.items()}

    def save(self) -> None:
        self.res["drains"] = self.drains()
        (self.out / "pd_loopback_rank0.json").write_text(json.dumps(self.res, default=str))


# ------------------------------------------------------------------------------------------------------ verdicts
def first_diff(a, b) -> int | None:
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return n if n is not None or len(a) == len(b) else min(len(a), len(b))


def verdicts(res: dict, rc: list, P: dict, dec) -> dict:
    ph = {p["name"]: p for p in res.get("phases", [])}

    def reqs(name):
        return list(ph.get(name, {}).get("reqs", {}).values())

    v, early = {}, any(x == 123 for x in rc) and not res.get("L7_started")
    imps = [(n, rid, d) for n, p in ph.items() if p["kind"] == "d" and n != "L7"
            for rid, d in (p.get("digests") or {}).items() if d["imported"]]
    bad = [(n, rid) for n, rid, d in imps if not d["equal"]]
    v["1a"] = dict(handoffs=len(imps), slices=sum(len(d["p"]) for *_, d in imps), unequal=bad, exit_123_before_L7=early,
                   verdict="PASS" if imps and not bad and not early else "FAIL")
    rows = {"id": [], "x": []}
    for case, *_ in CASES:
        ctrl = {(r["name"], r["g"]): r for r in reqs(case + "_C")}
        pre = {(r["name"], r["g"]): r for r in reqs(case)}
        for perm in PERMS:
            for r in reqs(f"{case}_{perm}"):
                cr, pr = ctrl.get((r["name"], r["g"])), pre.get((r["name"], r["src_g"]))
                rows["id" if perm == "id" else "x"].append(dict(
                    case=case, perm=perm, turn=r["name"], p=r["src_g"], d=r["g"], n=len(r["toks"]),
                    first_diff=first_diff(r["toks"], cr["toks"]) if cr else "no control",
                    p_cached=pr and pr["cached"], c_cached=cr and cr["cached"]))
    counted = [x for x in rows["id"] if x["p_cached"] == x["c_cached"]]
    mism = [x for x in counted if x["first_diff"] is not None]
    v["1b"] = dict(requests=len(counted), mismatches=mism, not_counted=[x for x in rows["id"] if x not in counted],
                   verdict="PASS" if counted and not mism else "FAIL")
    ctl = {(r["name"], r["g"]): r["toks"] for case, *_ in CASES for r in reqs(case + "_C")}
    v["controls_vs_g0"] = {f"{n}@{g}": first_diff(t, ctl.get((n, 0), [])) for (n, g), t in ctl.items() if g}
    off = {x["turn"]: [first_diff(ctl.get((x["turn"], 3), []), ctl.get((x["turn"], h), [])) for h in (0, 1, 2)]
           for x in mism}  # (the pre-registered neuron15 rule: confined to group 3, its control off groups 0-2's)
    v["1b"]["neuron15"] = dict(confined_to_group3=bool(mism) and all(x["d"] == 3 for x in mism), control_g3_vs_0_2=off,
                               device=bool(mism) and all(x["d"] == 3 for x in mism) and all(
                                   d is not None for ds in off.values() for d in ds))
    v["1c"] = dict(requests=len(rows["x"]), mismatching=[x for x in rows["x"] if x["first_diff"] is not None])
    l4, l4c = (reqs(n)[:1] for n in ("L4", "L4_C"))
    text = dec(l4[0]["toks"]) if dec and l4 else None
    v["L4"] = dict(text=text, answer=P.get("answer"), vs_control=first_diff(l4[0]["toks"], l4c[0]["toks"]) if l4 and
                   l4c else None, verdict=None if text is None else "PASS" if P["answer"] in text and not any(
                       f in text for f in P["forbidden"]) else "FAIL")
    m = (res.get("L5") or {}).get("at")
    fresh = [s[6][0] for i, s in enumerate(res.get("steps", [])) if s[0] == "L5" and s[1]]
    after = [s[6][0] for i, s in enumerate(res.get("steps", [])) if s[0] == "L5" and s[1] and m is not None and i >= m]
    v["L5"] = dict(first=fresh[:1], after_first_finish=after[:1], verdict="PASS" if fresh and after and after[0][:2] ==
                   fresh[0][1:3] and not any(after[0][2:]) else "FAIL")
    p6 = ph.get("L6", {})
    r6 = {r["src_g"]: r for r in reqs("L6")}  # (by P group: A 0, B 1, C 2)
    alloc_back = all(f == c for f, c in res.get("L6_alloc") or [[0, 1]])
    v["L6"] = dict(start=p6.get("start"), end=p6.get("end"), alloc=res.get("L6_alloc"),
                   fins={g: (r["fin"], len(r["toks"])) for g, r in r6.items()},
                   verdict="PASS" if p6 and p6["start"] == p6["end"] and alloc_back else "FAIL")
    v["L7"] = dict(rc=sorted(set(rc)), verdict="PASS" if res.get("L7_started") and rc and all(x == 123 for x in rc)
                   and not res.get("L7_survived") else "FAIL")
    v["timed"] = res.get("timed_summary")
    ws = (res.get("startup") or {}).get("warm_all") or []  # every rank's pd_xfer.warm (the stub: none)
    fbw = [r for r, w in enumerate(ws) if w.get("kda_fallback")]
    v["warm"] = dict(not_ok=[r for r, w in enumerate(ws) if w.get("ok") is False], kda_fallback=fbw,
                     static_slots=sorted({tuple(w.get("static_slots") or ()) for w in ws}),
                     verdict=None if not ws or all(w.get("ok") is None for w in ws) else "PASS" if all(
                         w.get("ok") for w in ws) and not fbw else "FAIL")
    fbp = {p["name"] for p in res.get("phases", []) if p.get("kda_fallback")}  # a KDA fallback fails its phase's lines
    for key, names in (("1a", {n for n, p in ph.items() if p["kind"] == "d" and n != "L7"}),
                       ("1b", {f"{case}_id" for case, *_ in CASES}), ("L4", {"L4"}), ("L5", {"L5"}), ("L6", {"L6"})):
        if fbp & names:
            v[key].update(kda_fallback=sorted(fbp & names), verdict="FAIL")
    v["prefill_repeat"] = res.get("repeat")
    v["drains"] = res.get("drains")
    return v


# ------------------------------------------------------------------------------------------------------ the job
def rank_env(r: int, n: int, core: int, master: int, extra: dict, profile: str = PROFILE) -> dict:
    """The service's rank environment (frontend._spawn_all / Replica.spawn), NEURON_RT_EXEC_TIMEOUT 600."""
    from merlin.serving.glm5_flash.service import settings as S

    env = dict(os.environ)
    env[S.PROFILE_ENV] = profile
    env.setdefault("GLM_MTP", str(S.PROFILES[profile].mtp_k))
    if os.environ.get("GLM_EXEC_BARRIER", "0") != "1":
        env["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
    env.setdefault("NEURON_LIBTORCH_COMPILATION_TIMEOUT", "7200")
    env.setdefault("NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS", "256")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.update(extra, NEURON_RT_EXEC_TIMEOUT=EXEC_TIMEOUT, GLM_FREE_HBM_PROBE="1", NEURON_RT_NUM_CORES="1",
               NEURON_RT_VISIBLE_CORES=str(core), LOCAL_RANK=str(r), LOCAL_WORLD_SIZE=str(n), RANK=str(r),
               WORLD_SIZE=str(n), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(master),
               NEURON_RT_ROOT_COMM_ID=f"127.0.0.1:{COMM_PORT}", PYTHONUNBUFFERED="1",
               PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))))
    return env


def supervise(a) -> int:
    from merlin.serving.glm5_flash.service import pd_handoff as H
    from merlin.serving.glm5_flash.service import pd_roles, pd_xfer
    from merlin.serving.glm5_flash.service import settings as S

    out = Path(a.out or os.environ.get("VIBESYS_ARTIFACTS_DIR") or "pd_loopback_out")
    out.mkdir(parents=True, exist_ok=True)
    cap = set(X.parse_cpulist(X.CAP))
    keep = set(os.sched_getaffinity(0)) - cap
    if keep:
        os.sched_setaffinity(0, keep)  # this process, its sampler and the ranks stay off the campaign's cap CPUs
    if a.dry:
        os.environ.update({S.STUB_FLAG: "1", "GLM_STUB_WORLD": "8", "GLM_STUB_TP": "2", "GLM_STUB_PREFILL_MS": "0",
                           "GLM_STUB_DECODE_MS": "0", "GLM_STUB_DECODE16_MS": "0"})
    health0, t0 = X.read_health(), time.time()
    stop = threading.Event()
    threading.Thread(target=X.sampler, args=(out / "outside.jsonl", stop), daemon=True).start()
    world, tp = S.topology(S.PROFILES[PROFILE])
    cores = (X.visible_cores() or list(range(world)))[:world]
    table = None if a.dry else pd_roles.core_table_or_none(print)
    nodes = [g // 2 if a.dry else table[cores[g * tp]][1] if table and cores[g * tp] in table
             else pd_roles.core_node(cores[g * tp]) for g in range(world // tp)]
    work = Path(tempfile.mkdtemp(prefix="pd_loopback_"))
    prompts, dec = build_prompts(a.dry)
    (work / "prompts.json").write_text(json.dumps(prompts))
    arenas = [H.Arena.create((256 << 20) if a.dry else int(a.arena_gb * 2 ** 30), f"glm_pd_lb{k}") for k in range(2)]
    placed = {}

    def prefault():
        for k, ar in enumerate(arenas):
            try:
                placed[k] = dict(H.prefault(ar, [c for c in H.node_cpus(k) if c not in cap]), pages=H.numa_pages(ar))
            except Exception as e:  # noqa: BLE001 - an optimization: the first copies fault the pages in instead
                placed[k] = f"prefault failed: {e}"

    pf = threading.Thread(target=prefault, daemon=True)
    if not a.dry:
        pf.start()
    def spawn(mode: str, profile: str, place: str, tag: str) -> tuple[list, list, list]:
        master = X._free_port()
        argv = ["--out", str(out), "--work", str(work), "--nodes", ",".join(map(str, nodes)), "--port", str(master),
                "--world", str(world), "--timed-not-before", str(a.timed_not_before), "--iters", str(a.iters),
                "--quiet-wait-s", str(a.quiet_wait_s), "--mode", mode, "--ptimed", str(a.ptimed), "--repeats",
                str(a.repeats), "--pdrop", str(a.pdrop)] + (
                    ["--dry"] if a.dry else [])
        procs, logs, cwds = [], [], []
        for r, core in enumerate(cores):
            cwds.append(tempfile.mkdtemp(prefix=f"{tag}_r{r}_"))  # (neuronx-cc runs in a fresh directory)
            env = rank_env(r, world, core, master, {pd_xfer.ARENAS_ENV: pd_xfer.arenas_env(arenas), **pd_roles
                                                    .placement_env(core, S.PROFILES[place], table, a.dry)}, profile)
            logs.append(out / f"{tag}_r{r:02d}.log")
            with open(logs[-1], "wb") as fh:
                procs.append(subprocess.Popen([sys.executable, "-m", MOD, "--rank", str(r), *argv], env=env,
                                              cwd=cwds[-1], stdin=subprocess.DEVNULL, stdout=fh,
                                              stderr=subprocess.STDOUT, pass_fds=tuple(ar.fd for ar in arenas)))
        print(f"{mode}: {len(procs)} ranks ({profile}) on cores {cores[0]}-{cores[-1]}, group nodes {nodes}, gloo "
              f"{master}", flush=True)
        return procs, logs, cwds

    def watch(procs, logs, want: dict, t_start: float, limit_s: float) -> tuple[str | None, dict]:
        marks, sizes, last, stopped, failed_at, pos = {}, None, time.time(), None, None, 0
        while any(p.poll() is None for p in procs):
            time.sleep(5)
            sz = [lp.stat().st_size if lp.exists() else 0 for lp in logs]
            if sz != sizes:
                sizes, last = sz, time.time()
            if sz[0] > pos:
                with open(logs[0], "rb") as fh:
                    fh.seek(max(0, pos - 256))
                    chunk = fh.read().decode(errors="replace")
                pos = sz[0]
                for k, m in want.items():
                    if k not in marks and m in chunk:
                        marks[k] = round(time.time() - t0, 1)
                        print(f"[{marks[k]:8.1f}s] rank 0: {k}", flush=True)
            bad = [r for r, p in enumerate(procs) if p.poll() not in (None, 0)]
            failed_at = failed_at or (time.time() if bad else None)
            if failed_at is not None and time.time() - failed_at > 120:
                stopped = f"rank(s) {bad} exited non-zero"
            elif time.time() - last > (a.stall_s if "warm" in marks else a.startup_stall_s):
                stopped = "stall: no rank printed"
            elif time.time() - t_start > limit_s:
                stopped = "timeout"
            if stopped:
                for p in procs:
                    if p.poll() is None:
                        p.kill()
                break
        return stopped, marks

    pc, pc_cwds, logs2 = None, [], []

    def pcheck():
        nonlocal pc, pc_cwds, logs2
        f = out / "pcheck.json"
        procs2, logs2, pc_cwds = spawn("pcheck", P_PROFILE, P_PROFILE, "pc")
        t2 = time.time()
        stopped2, marks2 = watch(procs2, logs2, {"selftest": "SELFTEST all ", "warm": "pcheck done",
                                                 "ptimed": "PTIMED start", "pdrop": "PDROP start"}, t2,
                                 a.pcheck_timeout_s)
        rc2 = [p.wait() for p in procs2]
        pc = json.loads(f.read_text()) if f.exists() else {}
        pc.update(rc=sorted(set(rc2)), stopped=stopped2, marks=marks2, seconds_total=round(time.time() - t2, 1))
        if not f.exists() or stopped2 or any(rc2):
            pc["verdict"] = "FAIL"

    if a.pcheck and a.pcheck_first:  # (plan 31 step 2: the prefill pool's timed arms first, a predictable window)
        pcheck()
    procs, logs, cwds, stopped, marks, rc = [], [], [], None, {}, []
    if pc is not None and pc.get("stop"):  # STOP: a byte differed in the P-pool part; nothing more runs
        stopped = f"not run: the P-pool part stopped ({pc.get('stop')})"
    elif a.loopback:
        procs, logs, cwds = spawn("loopback", PROFILE, PLACE_PROFILE, "lb")
        stopped, marks = watch(procs, logs, {"selftest": "SELFTEST all ", "warm": "loopback: warm-up done",
                                             "timed": "LOOPBACK timed: start", "L7": "LOOPBACK d L7"}, time.time(),
                               a.timeout_s)
        rc = [p.wait() for p in procs]
    if a.pcheck and not a.pcheck_first:  # (after the loopback's ranks are gone: L7 exits them with 123)
        pcheck()
    stop.set()
    if pf.is_alive():
        pf.join(60)
    f0 = out / "pd_loopback_rank0.json"
    res = json.loads(f0.read_text()) if f0.exists() else {}
    health1 = X.read_health()
    devs = range(4, 16) if not a.dry else ()
    cores_found = [str(p) for d in [out, work, *cwds, *pc_cwds] for p in Path(d).rglob("core*")
                   if p.is_file() and (p.name == "core" or p.name[5:].isdigit() and p.name[4] == ".")]  # (core dumps)
    v = verdicts(res, rc, prompts, dec) if a.loopback else {}  # (plan 37 `--loopback 0`: the P-pool part only)
    lines = {r: lp.read_text(errors="replace").count("PD_KDA_FALLBACK") for r, lp in enumerate(logs) if lp.exists()}
    lines = {r: n for r, n in lines.items() if n}  # (every fallback line must be one a verdict above already failed)
    attributed = a.loopback and (v["warm"]["kda_fallback"] or any(v[k].get("kda_fallback") for k in (
        "1a", "1b", "L4", "L5", "L6")) or res.get("timed_kda_fallback"))
    v["kda_lines"] = dict(ranks=lines, verdict="PASS" if not lines else "FAIL" if not attributed else "attributed")
    v["health"] = dict(before_ok=X.health_ok(health0, devs), after_ok=X.health_ok(health1, devs),
                       unchanged=health0 == health1, verdict="PASS" if health0 == health1 and X.health_ok(
                           health1, devs) and not cores_found else "FAIL", core_files=cores_found)
    v["pcheck"] = dict(verdict=None) if pc is None else {k: pc.get(k) for k in (
        "verdict", "profile", "arena_pages", "line_gib", "min_free_held_gib", "rc", "stopped", "seconds_total")}
    v["ptimed"] = ((pc or {}).get("timed") or {}).get("summary")  # (plan 31 step 2's lines)
    v["pdrop"] = (pc or {}).get("drops")  # (plan 37's forced drop sites)
    nrt = {}  # plan 31's KILL line: any runtime error or timeout (outside the free-HBM probes' refusal dumps)
    for lp in [*logs, *logs2]:
        if lp.exists():
            bad = [ln.strip()[:300] for ln in lp.read_text(errors="replace").splitlines()
                   if ("ERROR" in ln and any(k in ln for k in ("NRT", "TDRV", "NCCL", "ENC:", "NMGR")) and not any(
                       b in ln for b in NRT_BENIGN)) or ("NRT" in ln and "imeout" in ln)]
            if bad:
                nrt[lp.name] = dict(n=len(bad), first=bad[:3])
    v["nrt_errors"] = dict(logs=nrt, verdict="PASS" if not nrt else "KILL")
    summary = dict(verdicts=v, rc=rc, stopped=stopped, marks=marks, seconds=round(time.time() - t0, 1), pcheck=pc,
                   startup=res.get("startup"), arenas=placed, nodes=nodes, health_before=health0, health_after=health1,
                   validity=VALIDITY, outside=[w for w in res.get("timed", [])])
    (out / "pd_loopback.json").write_text(json.dumps(summary, indent=1, default=str))
    for k in ("warm", "1a", "1b", "L4", "L5", "L6", "L7", "health", "kda_lines", "timed", "pcheck", "pdrop",
              "nrt_errors"):
        if k in v:
            print(f"{k}: {(v[k] or {}).get('verdict')}", flush=True)
    print(f"PTIMED_SUMMARY {json.dumps(v['ptimed'], default=str)}", flush=True)
    if a.pdrop:  # plan 37: per arm the drops per site (counts, waits) and the checks; every mismatch, one line each
        d = v["pdrop"] or {}
        keep = ("verdict", "skipped", "arms", "references", "totals")
        print(f"PDROP_SUMMARY {json.dumps({k: d.get(k) for k in keep}, default=str)}", flush=True)
        for m in d.get("mismatches") or []:
            f, ar_ = m.get("first") or {}, {k: x_["n_diff"] for k, x_ in m["areas"].items()}
            cols = ("arm", "round", "phase", "rid", "kind", "rank", "group", "fail", "n_diff", "n_scribble", "verdict")
            print("PDROP_MISMATCH " + " ".join(f"{k}={m.get(k)}" for k in cols)
                  + f" first={json.dumps(f)} areas={json.dumps(ar_)} page={json.dumps(m.get('page'))} "
                    f"sample={json.dumps(m.get('sample'))}", flush=True)
        for w in d.get("w3_waves_dirty") or []:
            print("PDROP_W3 " + json.dumps({k: (w[k] if k in ("arm", "round", "rid", "rank") else
                                                dict(n_diff=w[k]["n_diff"], first=w[k]["first"])) for k in w}),
                  flush=True)
    print(f"timed: {json.dumps(v.get('timed'))}\nrc {sorted(set(rc))}, stopped {stopped}", flush=True)
    for ar in arenas:
        ar.close()
    bad_drop = a.pdrop and not a.dry and ((pc or {}).get("drops") or {}).get("verdict") != "PASS"
    return 1 if stopped or (pc is not None and pc.get("stopped")) or (any(rc) and not res.get("L7_started")) \
        or bad_drop else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--timed-not-before", type=float, default=0.0, help="epoch seconds; 0: no timed part")
    ap.add_argument("--iters", type=int, default=24)  # pipelined iterations per timed window
    ap.add_argument("--mode", default="loopback", choices=("loopback", "pcheck"))
    ap.add_argument("--pcheck", type=int, default=1)  # 0: no P-pool check after the loopback
    ap.add_argument("--pcheck-timeout-s", type=float, default=3600.0)
    ap.add_argument("--pcheck-first", type=int, default=0)  # 1: the P-pool part before the loopback (plan 31 step 2)
    ap.add_argument("--ptimed", type=int, default=0)  # 1: plan 31 step 2's timed export arms in the P-pool part
    ap.add_argument("--repeats", type=int, default=1)  # 0: no prefill-repeat phases (plan 19's digests: information)
    ap.add_argument("--pdrop", type=int, default=0)  # 1: plan 37's forced drop sites in the P-pool part (`p_drops`)
    ap.add_argument("--loopback", type=int, default=1)  # 0: no loopback part (plan 37: the P-pool part alone)
    ap.add_argument("--quiet-wait-s", type=float, default=1200.0)
    ap.add_argument("--arena-gb", type=float, default=16.0)
    ap.add_argument("--timeout-s", type=float, default=8400.0)
    ap.add_argument("--startup-stall-s", type=float, default=3600.0)  # (the AgentX profiles' warmup_stall_s)
    ap.add_argument("--stall-s", type=float, default=900.0)
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--world", type=int, default=0)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--work", default="")
    ap.add_argument("--nodes", default="")
    a = ap.parse_args()
    if a.rank is not None:
        rank_main(a)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)  # (its outputs are written and the pool passed its last barrier: no interpreter / gloo teardown,
        # which can hang a rank at exit (the CPU dry run's P-pool check, one run in three))
    sys.exit(supervise(a))


if __name__ == "__main__":
    main()
