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
PCHECK_LINE_GIB = 0.4  # the lead's frozen line: min free HBM per rank with the streamed-export buffers held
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
        held, finish = hold_export(eng, ecfg, a.rank)
        with_held = W.free_hbm_probe(eng, log) if held is not None else None
        finish()
        rows = W.replica_gather(dict(rank=a.rank, core=os.environ.get("NEURON_RT_VISIBLE_CORES"), free_gib=mine,
                                     free_held_gib=with_held, held=held))
        if a.rank == 0:
            low = [r["free_held_gib"] for r in rows if r["free_held_gib"] is not None]
            res = dict(profile=prof.name, arena_pages=ecfg.arena_tokens // pd_xfer.PAGE, line_gib=PCHECK_LINE_GIB,
                       min_free_held_gib=min(low) if low else None,
                       verdict=None if not low else "PASS" if min(low) >= PCHECK_LINE_GIB else "FAIL", ranks=rows,
                       seconds=dict(engine=t[1] - t[0], selftest=t[2] - t[1], pd_warm=t[3] - t[2], warmup=t[4] - t[3]),
                       selftest=st, determinism=det, warm_all=warm_all, warm_ms=timing, placement=placed)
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


def hold_export(eng, ecfg, rank: int):
    """The P-pool check: a streamed export's most in-flight gather outputs on this rank (the pump launches one unit per
    piece and reads the one before: two adjacent units of a 4-page record, the largest pair), held until finish().
    -> (info, finish); (None, no-op) on the CPU stub."""
    from merlin.serving.glm5_flash.service import pd_handoff as H
    from merlin.serving.glm5_flash.service import pd_xfer

    if not hasattr(eng, "handoff"):
        return None, lambda: None
    g = pd_xfer.record_of(eng, rank % ecfg.tp, ecfg.tp, pd_xfer.cp_of(ecfg)).x.geom
    sizes = [2 * g.page_bytes, 2 * g.page_bytes, g.ring_bytes, g.kda_bytes]  # its units: 2 + 2 pages, rings, KDA
    i = max(range(1, 4), key=lambda k: sizes[k - 1] + sizes[k])
    npg = ecfg.arena_tokens // pd_xfer.PAGE
    a = H.Arena.create(g.slice_bytes(4), "glm_pd_pcheck")
    e = eng.export_begin(H.Slice(a, 0, g), [npg - 4, npg - 3, npg - 2, npg - 1], 1, gather_pages=pd_xfer.GATHER_PAGES,
                         rid=1)
    for k in range(i + 1):  # units i - 1 and i launched and unread
        e.launch(tick=k)
        e.read(upto=k - 2)

    def finish():
        e.finish()
        a.close()

    return dict(units=[i - 1, i], bytes=sizes[i - 1] + sizes[i]), finish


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
            if twice:
                yield from self.repeat(case, recs)
            for perm, dst in PERMS.items():
                yield from self.decode(f"{case}_{perm}", [[(recs[n, g], dst[g], mt) for g in GROUPS] for n in turns],
                                       recs.values())
            yield from self.run("c", case + "_C", [[(n, g, mt) for g in GROUPS] for n in turns])
            self.release(recs)
        recs = yield from self.run("p", "L4", [[("v400k", 1, 16)]])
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
                "--quiet-wait-s", str(a.quiet_wait_s), "--mode", mode] + (["--dry"] if a.dry else [])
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

    procs, logs, cwds = spawn("loopback", PROFILE, PLACE_PROFILE, "lb")
    stopped, marks = watch(procs, logs, {"selftest": "SELFTEST all ", "warm": "loopback: warm-up done",
                                         "timed": "LOOPBACK timed: start", "L7": "LOOPBACK d L7"}, t0, a.timeout_s)
    rc = [p.wait() for p in procs]
    pc, pc_cwds = None, []
    if a.pcheck:  # (after the loopback's ranks are gone: L7 exits them with 123)
        f = out / "pcheck.json"
        procs2, logs2, pc_cwds = spawn("pcheck", P_PROFILE, P_PROFILE, "pc")
        t2 = time.time()
        stopped2, marks2 = watch(procs2, logs2, {"selftest": "SELFTEST all ", "warm": "pcheck done"}, t2,
                                 a.pcheck_timeout_s)
        rc2 = [p.wait() for p in procs2]
        pc = json.loads(f.read_text()) if f.exists() else {}
        pc.update(rc=sorted(set(rc2)), stopped=stopped2, marks=marks2, seconds_total=round(time.time() - t2, 1))
        if not f.exists() or stopped2 or any(rc2):
            pc["verdict"] = "FAIL"
    stop.set()
    if pf.is_alive():
        pf.join(60)
    f0 = out / "pd_loopback_rank0.json"
    res = json.loads(f0.read_text()) if f0.exists() else {}
    health1 = X.read_health()
    devs = range(4, 16) if not a.dry else ()
    cores_found = [str(p) for d in [out, work, *cwds, *pc_cwds] for p in Path(d).rglob("core*")
                   if p.is_file() and (p.name == "core" or p.name[5:].isdigit() and p.name[4] == ".")]  # (core dumps)
    v = verdicts(res, rc, prompts, dec)
    lines = {r: lp.read_text(errors="replace").count("PD_KDA_FALLBACK") for r, lp in enumerate(logs) if lp.exists()}
    lines = {r: n for r, n in lines.items() if n}  # (every fallback line must be one a verdict above already failed)
    attributed = v["warm"]["kda_fallback"] or any(v[k].get("kda_fallback") for k in ("1a", "1b", "L4", "L5", "L6")) \
        or res.get("timed_kda_fallback")
    v["kda_lines"] = dict(ranks=lines, verdict="PASS" if not lines else "FAIL" if not attributed else "attributed")
    v["health"] = dict(before_ok=X.health_ok(health0, devs), after_ok=X.health_ok(health1, devs),
                       unchanged=health0 == health1, verdict="PASS" if health0 == health1 and X.health_ok(
                           health1, devs) and not cores_found else "FAIL", core_files=cores_found)
    v["pcheck"] = dict(verdict=None) if pc is None else {k: pc.get(k) for k in (
        "verdict", "profile", "arena_pages", "line_gib", "min_free_held_gib", "rc", "stopped", "seconds_total")}
    summary = dict(verdicts=v, rc=rc, stopped=stopped, marks=marks, seconds=round(time.time() - t0, 1), pcheck=pc,
                   startup=res.get("startup"), arenas=placed, nodes=nodes, health_before=health0, health_after=health1,
                   validity=VALIDITY, outside=[w for w in res.get("timed", [])])
    (out / "pd_loopback.json").write_text(json.dumps(summary, indent=1, default=str))
    for k in ("warm", "1a", "1b", "L4", "L5", "L6", "L7", "health", "kda_lines", "timed", "pcheck"):
        print(f"{k}: {(v[k] or {}).get('verdict')}", flush=True)
    print(f"timed: {json.dumps(v['timed'])}\nrc {sorted(set(rc))}, stopped {stopped}", flush=True)
    for ar in arenas:
        ar.close()
    return 1 if stopped or (pc is not None and pc.get("stopped")) or (any(rc) and not res.get("L7_started")) else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--timed-not-before", type=float, default=0.0, help="epoch seconds; 0: no timed part")
    ap.add_argument("--iters", type=int, default=24)  # pipelined iterations per timed window
    ap.add_argument("--mode", default="loopback", choices=("loopback", "pcheck"))
    ap.add_argument("--pcheck", type=int, default=1)  # 0: no P-pool check after the loopback
    ap.add_argument("--pcheck-timeout-s", type=float, default=3600.0)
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
