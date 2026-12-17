"""Plan 55 J1: the prefill MoE's router and esplit tables on the device (ops/moe_prep*.py) at T = 8192, EP16 (E_L =
32), in plan 48's 16-rank world, composed with plan 54's esplit kernel and the chunk-tail reduce-scatter, against the
served routed path (ws_full + today's RS) in the same job.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_prep
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_prep --summarize <dir with p55_rows.jsonl>

Same rules as p0a / p50: one process per LNC2 logical core, a gloo world, in-graph functional collectives, the NRT
system profile only (no NTFF, no DGE notifications), neuronx-cc cwd in a fresh temp dir per rank, a heartbeat
watchdog (--stall), every execution preceded by a CPU barrier and synced; a region with collectives inside is queued
behind a tiny device all-reduce that absorbs the barrier's start skew (Sweep.run, j237). Every rank holds its 32
experts of each --layers layer (bench_moe_fp8.load_moe; x8pc forms for esplit, the checkpoint's block-scaled bytes
for ws_dq) and the replicated router gate. Inputs: x [8192, H] BF16 random (seed 8192) or real-text proxies
(text_proxy_rows), the same on every rank; rank r's own rows are x[512 r : 512 (r + 1)]. Sets: layers x {random,
text} (j188's four).

1. Self-tests on every rank before any timing (every metric is the max over ranks; a failing kernel's regions are
   not timed; the job exits 1 after the timing of the rest):
   k1         K1 on the own rows: top-10 ids in order vs the XLA router (moe_router_torch_topk_first) on the device
              on the same rows; the gathered records vs the XLA router on all 8192 rows; a differing row passes only
              as an XLA-side tie (host fp32 logits at the differing positions within 2e-5 relative); weights within
              1e-4; K1 on all 8192 rows (rep) bitwise equal to the gathered records; the gathered records' hash equal
              on all ranks.
   k2_routes  K2 on records packed from torch routes (the host router at the 4 sets; uniform / padded / none at
              T = 8192; all at NMB 648): every table bitwise equal to moe_prep.prep_tables_ref and to
              moe_esplit.esplit_tables (world 16, the chunk-tail layout), LH equal to the emulation.
   e2e        the e2e_a region's tables (K1 -> AG -> K2) bitwise equal to prep_tables_ref of the gathered records.
   es_tables  es_dr on the e2e tables == es_dr on host tables of the same routes (the routed rows, bitwise).
   es_dr      moe_esplit.es_self_test of the new table format (T = 8192 uniform, text, T = 512 padded; layer 1;
              rel < ES_TOL, rows < ES_ROW_TOL).
   composed   the composed output (the rank's 512 rows after the RS) vs the baseline's: Frobenius rel < 0.15 (es_dr
              x8pc vs ws_dq numerics; a layout error gives ~1).
2. Regions (device time per call, median over --iters; ranks 0 and 8, all 16 ranks for composed / base / es_dr /
   ws_full; per set unless noted):
     k1_s     K1 on the own 512 rows                       k1_r      K1 on all 8192 rows (the rep fallback's router)
     ag_rec   AG of the [512, 20] records (one set)        ag_x / ag_xr  AG of [512, H] / [528, H] BF16 (one set)
     rs_x / rs_xt  RS of [8192, H] / [8448, H] BF16 (one set: today's / the chunk-tail buffer)
     k2       K2 on gathered records; k2_A (phase A to the token table), k2_AB (through the barrier), k2_nonz
              (nonzero_with_count replaced by a copy): ablations with live outputs (rule D1)
     e2e_a    K1 -> AG(rec) -> K2 (exchange a)             e2e_b = k1_s + (ag_xr - ag_x) + k2 (exchange b, derived)
     rep      K1 on 8192 rows -> K2 (the operator-rule-literal replicated fallback)
     xla_router, map_ws (wstat_inputs' mapping), router_map_ws: j188's controls
     es_dr    esplit on host tables (inputs)              ws_full   wstat_inputs + ws_dq kernel + combine -> BF16
     composed K1 -> AG(rec) -> K2 -> es_dr -> RS([8448, H]) (the rank's rows: the first 512 of its 528)
     base     ws_full -> RS([8192, H]) (served, without the router)    base_r   XLA router + base
Lines (lead, 2026-12-13): GO if composed <= 0.6 x base at the slowest rank (rank 8, L40 text); KILL if > 0.8. Plan
55's own: go e2e_a <= 250 us at all sets on ranks 0 and 8; kill e2e_a > 400, k2 > 250, or an id / table mismatch not
shown to be an XLA-side tie. Rows -> $VIBESYS_ARTIFACTS_DIR/p55_rows.jsonl, summary -> p55_summary.json.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import statistics
import time
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common

H = 2560
T = 8192
WORLD = 16
ROWS_FILE = "p55_rows.jsonl"
SUMMARY_FILE = "p55_summary.json"
NMB_ALL = 648  # the stage bucket of the "all" case (T K / 128 + 8)
TOL_W = 1e-4  # K1 weights vs the XLA router's, max abs
TIE_REL = 2e-5  # host-logit gap at the differing positions below which a differing row is an XLA-side tie
TOL_COMPOSED = 0.15
LINES = dict(go_ratio=0.6, kill_ratio=0.8, go_e2e_us=250.0, kill_e2e_us=400.0, kill_k2_us=250.0, headline_rank=8,
             headline_set="L40 text")
# frozen predictions (us per call; per-core DMA 5.4 us / MB, j229): central (low, high)
PRED = {"k1_s": (30, 22, 45), "ag_rec": (45, 30, 80), "k2": (120, 80, 180), "k2_nonzero_cost": (40, 20, 65),
        "k2_A": (35, 25, 50), "k2_AB": (85, 60, 120), "e2e_a": (195, 140, 280), "e2e_b": (160, 110, 240),
        "ag_x": (300, 230, 380), "ag_xr_minus_ag_x": (10, 3, 20), "rs_x": (300, 230, 380),
        "rs_xt_minus_rs_x": (10, 3, 20), "k1_r": (200, 160, 250), "rep": (320, 260, 400),
        "xla_router": (442, 420, 465), "map_ws": (569, 540, 600), "es_dr_r0": (1170, 1000, 1400),
        "es_dr_r8_L40_text": (1600, 1300, 1900), "ws_full_r0": (3585, 3300, 3800),
        "composed_r0": (1680, 1450, 1950), "composed_r8_L40_text": (2100, 1750, 2500),
        "ratio_r8_L40_text": (0.46, 0.38, 0.58), "ratio_r0": (0.44, 0.37, 0.52)}
SETS_ONE = ("ag_rec", "ag_x", "ag_xr", "rs_x", "rs_xt")
ALL_RANK_REGIONS = ("composed", "base", "es_dr", "ws_full")
K1_REGIONS = ("k1_s", "k1_r", "ag_rec", "e2e_a", "rep", "composed")
K2_REGIONS = ("k2", "k2_A", "k2_AB", "k2_nonz", "e2e_a", "rep", "composed")
ES_REGIONS = ("es_dr", "composed")
COLL_REGIONS = ("composed", "base", "base_r", "e2e_a", "ag_rec", "ag_x", "ag_xr", "rs_x", "rs_xt")  # timed after a sync
# es_dr's self-test vs its host emulation: rel < 1e-2 (es_self_test's default 5e-3), every row < 0.1 (unchanged).
# j237: rank 8's experts (layer 1) at T = 512 padded gave rel 5.3e-3, row max 1.8e-2 (j229, rank 0: 3.6e-3, 2.4e-2).
# The dr mode re-quantizes h to E4M3 per token, so any silu difference flips roundings: on the host a 2^-12 relative
# silu perturbation alone moves the emulation by 4.0e-3 at rank 8 (3.0e-3 at rank 0), 2^-10 by 6.5e-3 (5.3e-3).
ES_TOL, ES_ROW_TOL = 1e-2, 0.1
NAMES = ("hdr", "idx", "tt", "zt", "mt", "cnt", "LH")


# ------------------------------------------------------------------------------------------- rank-side timing
class Sweep:
    """One compiled region over a list of argument sets: compile + first call per set (barriers around), agree
    across ranks, warm, then every set's calls under the NRT system profile of the profiled ranks; per set the median
    over iters of the summed device time of a call's launches, gathered to rank 0's row."""

    def __init__(self, rank, world, beat, out_path, iters, warm, label, cores, prof_ranks):
        import torch
        import torch.distributed as dist

        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

        self.torch, self.dist, self.rt = torch, dist, rt
        self.rank, self.world, self.beat, self.out = rank, world, beat, Path(out_path)
        self.iters, self.warm, self.label, self.cores, self.prof_ranks = iters, warm, label, cores, prof_ranks

    def barrier(self):  # dist.barrier() trips on the PrivateUse1 hooks; a CPU all_reduce is a barrier on gloo
        self.dist.all_reduce(self.torch.zeros(1))

    def agree(self, ok: bool) -> bool:
        t = self.torch.tensor([0.0 if ok else 1.0])
        self.dist.all_reduce(t)
        return float(t.item()) == 0.0

    def row(self, **kw):
        if self.rank == 0:
            r = dict(group=self.label, world=self.world, time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **kw)
            with open(self.out, "a") as f:
                f.write(json.dumps(r, default=str) + "\n")
            print("ROW " + json.dumps(r, default=str)[:1500], flush=True)

    def run(self, name: str, f, arg_sets: list, labels: list, prof_ranks=None, sync=None, **meta):
        """sync: a compiled tiny device all-reduce enqueued (not waited on) before every call of a region with
        collectives inside. j237: the CPU (gloo ring) barrier releases the ranks ~300 us apart (rank 0 first, rank 1
        last), so a standalone collective's device time was that start skew (rs_x 4994 us at rank 0, 2429 at rank 8;
        base - ws_full rising from ~200 us at rank 1 to ~5100 at rank 0). The sync absorbs the skew and the region,
        queued behind it, starts on every rank as the all-reduce retires: lockstep, as inside the engine's
        many-layer region. The sync's execution is the first of each call's and is reported apart (sync_us), not
        summed into us."""
        rt, torch = self.rt, self.torch
        prof_ranks = self.prof_ranks if prof_ranks is None else prof_ranks
        ok, err = True, None

        def call(args):
            if sync is not None:
                sync()
            return f(*args)

        t0 = time.time()
        self.beat(f"{name}: compile + first calls")
        for args in arg_sets:
            self.barrier()
            if ok:
                try:
                    rt.wait(call(args))
                except Exception as e:  # noqa: BLE001 - recorded in the row
                    ok, err = False, f"{type(e).__name__}: {str(e)[:800]}"
            self.barrier()
        if not self.agree(ok):
            self.row(name=name, part="time", error=err or "another rank failed", **meta)
            return None
        compile_s = round(time.time() - t0, 1)
        self.beat(f"{name}: warm")
        for args in arg_sets:
            for _ in range(self.warm):
                self.barrier()
                rt.wait(call(args))
        self.barrier()
        prof, rtm = None, None
        if self.rank in prof_ranks:
            prof = Path(common.fresh_tmp("p55_prof_"))
            rtm = torch.classes.neuron.Runtime()
            rtm.start_profiling(str(prof), ["system_profile"], [0], None, None)
        self.beat(f"{name}: timed")
        try:
            for args in arg_sets:
                for _ in range(self.iters):
                    self.barrier()
                    rt.wait(call(args))
        finally:
            if rtm is not None:
                rtm.stop_profiling()
        mine = None
        if prof is not None:
            try:
                from merlin.serving.qwen3_8_flash_next.neuron.sim_l1.collectives import _export

                spans = _export(prof)
                execs = sorted(e for v in spans.values() for e in v)
                n = len(arg_sets) * self.iters
                if not execs or len(execs) % n:
                    raise RuntimeError(f"{len(execs)} executions in the profile is not a multiple of {n}")
                k = len(execs) // n
                k0 = 1 if sync is not None else 0
                if k <= k0:
                    raise RuntimeError(f"{k} executions per call with a sync")
                mine = []
                for s in range(len(arg_sets)):
                    per = [execs[(s * self.iters + c) * k:(s * self.iters + c + 1) * k] for c in range(self.iters)]
                    calls = sorted(sum(ms for _, ms in e[k0:]) for e in per)
                    d = dict(us=round(1e3 * statistics.median(calls), 2), min_us=round(1e3 * calls[0], 2),
                             p90_us=round(1e3 * calls[int(0.9 * (self.iters - 1))], 2), launches=k - k0)
                    if k0:  # the sync's own time (the start skew it absorbed) and its end -> the region's start
                        d.update(sync_us=round(1e3 * statistics.median(e[0][1] for e in per), 2),
                                 gap_us=round(statistics.median((e[1][0] - e[0][0]) / 1e3 - 1e3 * e[0][1]
                                                                for e in per), 2))
                    mine.append(d)
            except Exception as e:  # noqa: BLE001
                mine = {"error": f"profile: {type(e).__name__}: {str(e)[:600]}"}
            finally:
                shutil.rmtree(prof, ignore_errors=True)
        allr = [None] * self.world
        self.dist.all_gather_object(allr, mine)
        rows = []
        for s, lab in enumerate(labels):
            per = {str(r): (allr[r][s] if isinstance(allr[r], list) else allr[r]) for r in prof_ranks}
            row = dict(name=name, part="time", compile_s=compile_s, iters=self.iters, **lab, **meta,
                       us={r: v.get("us") for r, v in per.items() if isinstance(v, dict)}, ranks=per)
            self.row(**row)
            rows.append(row)
        self.barrier()
        return rows


def tie_check(xrows, gate, tid, rid) -> tuple[int, float, int]:
    """(rows whose ids differ and are not an XLA-side tie, the largest relative host-logit gap at the differing
    positions, rows whose ids differ): host fp32 logits of the BF16 rows and gate."""
    import torch

    rows = (tid != rid).any(1).nonzero().flatten()
    if not len(rows):
        return 0, 0.0, 0
    lg = xrows[rows].float() @ gate.float().t()
    a, b = lg.gather(1, tid[rows].long()), lg.gather(1, rid[rows].long())
    gap = (a - b).abs().max(1).values / b.abs().max(1).values.clamp_min(1e-30)
    return int((gap > TIE_REL).sum()), float(gap.max()), int(len(rows))


def rank_main(rank: int, world: int, pack: dict) -> None:
    beat = common.Beat(pack["hb"], rank)
    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import p0a

    torch, dist, rt, wg, dev = p0a._setup_rank(rank, "p55")
    torch._dynamo.config.cache_size_limit = 4096
    torch._dynamo.config.accumulated_recompile_limit = 1 << 20
    import torch.distributed._functional_collectives as fc

    from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import device_weights, load_moe
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit as E
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep as P
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_wstat as W

    label = pack["label"]
    B = Sweep(rank, world, beat, pack["out"], pack["iters"], pack["warm"], label, pack["cores"], pack["prof_ranks"])
    S = T // world
    layers = pack["layers"]
    skip = set(pack["skip"])
    failures, bad = [], set()

    def check(tag, key, fn, crit, **extra):
        """fn() -> dict of local float metrics (no collectives inside); the max over ranks of every metric (inf where
        a rank raised) decides crit(metrics)."""
        err = None
        try:
            r = fn()
        except Exception as e:  # noqa: BLE001 - recorded in the row
            r, err = {}, f"{type(e).__name__}: {str(e)[:900]}"
        keys = sorted(r) if r else []
        names = [None] * world
        dist.all_gather_object(names, keys)
        keys = max(names, key=len)
        vec = torch.tensor([float(r.get(k, float("inf"))) for k in keys] + [0.0 if err is None else 1.0],
                           dtype=torch.float64)
        dist.all_reduce(vec, op=dist.ReduceOp.MAX)
        m = dict(zip(keys, vec[:-1].tolist()))
        ok = bool(vec[-1] == 0) and bool(keys) and crit(m)
        errs = [None] * world
        dist.all_gather_object(errs, err)
        B.row(name=f"selftest_{tag}", part="selftest", key=key, ok=ok, any_rank_raised=bool(vec[-1] > 0),
              errors={str(i): e for i, e in enumerate(errs) if e}, **m, **extra)
        if not ok:
            failures.append(f"{tag} {key}: {m} {[e for e in errs if e][:2]}")
            print(f"SELF-TEST FAILED {tag} {key}: {m} {[e for e in errs if e][:2]}", flush=True)
        return ok

    def device_step(what, fn):
        """A device call with collectives inside: every rank runs it; agreed success (a rank that raises makes the
        others wait in the collective until the watchdog's stall bound)."""
        out, err = None, None
        try:
            out = fn()
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:900]}"
            print(f"[r{rank}] {what}: {err}", flush=True)
        ok = B.agree(err is None)
        if not ok:
            B.row(name=f"device_step {what}", part="selftest", ok=False, rank0_error=err)
            failures.append(f"device step {what}: {err or 'another rank failed'}")
        return out if ok else None

    # ---- weights, inputs, host routes and tables
    Wt = {}
    for L in layers:
        beat(f"load weights layer {L}")
        host = load_moe(pack["model_dir"], L, rank, world=world, ep=world)
        pc_dev, pc_host = E.pc_device(host, dev)
        gate = host["gate"].to(torch.bfloat16)
        Wt[L] = dict(host=host, ws=device_weights(M, host, dev), pc=tuple(E.pc_forms(pc_dev)), pc_host=pc_host,
                     gate=gate, gate_d=gate.to(dev), gt_d=P.gate_t(gate).to(dev))
    host0 = Wt[layers[0]]["host"]
    es, EL = int(host0["expert_start"]), host0["w_gu"].shape[0]
    X = {"random": torch.randn(T, H, generator=torch.Generator().manual_seed(T)).to(torch.bfloat16),
         "text": torch.load(pack["x_path"])[:T].contiguous()}
    Xd = {r: v.to(dev) for r, v in X.items()}
    Xo = {r: v[rank * S:(rank + 1) * S].contiguous().to(dev) for r, v in X.items()}
    sets = [(L, r) for L in layers for r in ("random", "text")]
    lab = {s: dict(layer=s[0], routing=s[1], set=f"L{s[0]} {s[1]}") for s in sets}
    beat("host routes + tables")
    routes = {}
    for s in sets:
        tw, tid, _ = M.moe_router_torch_topk_first(X[s[1]].float(), Wt[s[0]]["gate"].float())
        routes[s] = (tw.float(), tid)
    need = max(E.esplit_tables(E.local_affinities(tw, tid, es, EL), world=world)[1]["stage_nmb"]
               for tw, tid in routes.values())
    v = torch.tensor([float(need)])
    dist.all_reduce(v, op=dist.ReduceOp.MAX)
    NMB = int(v.item())
    host_tabs = {s: E.esplit_tables(E.local_affinities(*routes[s], es, EL), world=world, nmb=NMB) for s in sets}
    st_all = [None] * world
    dist.all_gather_object(st_all, {lab[s]["set"]: {k: host_tabs[s][1][k] for k in (
        "positions", "units", "multi_tokens", "local_assignments", "stage_nmb", "stage_blocks", "zero_tiles",
        "phase2_tiles") if k in host_tabs[s][1]} for s in sets})
    B.row(name="routing_stats", part="selftest", nmb=NMB, per_rank=st_all)
    e0_d = torch.tensor([[es]], dtype=torch.int32).to(dev)
    LAY = P.layout(T, EL, world, NMB)
    sd_d, wd_d = P.shape_args(LAY, dev)
    sd648 = torch.zeros(1, NMB_ALL, dtype=torch.int32).to(dev)
    tw_d = {s: routes[s][0].to(dev) for s in sets}
    tid_d = {s: routes[s][1].long().to(dev) for s in sets}
    rec_h = {s: P.pack_records(*routes[s]).to(dev) for s in sets}
    htab_d = {s: tuple(host_tabs[s][0][n].to(dev) for n in E.TABLE_NAMES[:6]) for s in sets}

    kern_es = E._KERNELS["es_dr"][E.NPROG]
    ws_k = W.wstat_kernel("ws_dq")[W.NPROG]
    PR = W.ROWS["ws_dq"]

    def k1(x, g):
        return P.route_records(x, g)

    def k2(rec, e0, sd, wd, v="k2"):
        o = P.prep_tables(rec, e0, sd, wd, v)
        return tuple(o[n] for n in NAMES)

    def ag(t):
        return fc.all_gather_tensor(t, 0, wg)

    def rs(t):
        return fc.reduce_scatter_tensor(t, "sum", 0, wg)

    def ws_full(x, tw, tid, w):
        return W.combine(ws_k(*W.wstat_inputs(x, tw, tid, w, es, PR)), T, H).to(torch.bfloat16)

    def router(x, g):
        tw, tid, _ = M.moe_router_torch_topk_first(x, g)
        return tw.float(), tid

    def composed(xo, x, g, e0, sd, wd, wgu, sgu, wdn, sdn):
        t = k2(ag(k1(xo, g)), e0, sd, wd)
        return rs(kern_es(x, wgu, sgu, wdn, sdn, *t[:6], sd)[0])

    F = dict(
        k1_s=rt.compile(k1), k1_r=rt.compile(lambda x, g: k1(x, g)), rec=rt.compile(lambda x, g: ag(k1(x, g))),
        router_own=rt.compile(lambda x, g: router(x, g)), xla_router=rt.compile(router),
        k2=rt.compile(lambda r_, e0, sd, wd: k2(r_, e0, sd, wd, "k2")),
        k2_648=rt.compile(lambda r_, e0, sd, wd: k2(r_, e0, sd, wd, "k2")),
        k2_A=rt.compile(lambda r_, e0, sd, wd: k2(r_, e0, sd, wd, "k2_A")),
        k2_AB=rt.compile(lambda r_, e0, sd, wd: k2(r_, e0, sd, wd, "k2_AB")),
        k2_nonz=rt.compile(lambda r_, e0, sd, wd: k2(r_, e0, sd, wd, "k2_nonz")),
        e2e_a=rt.compile(lambda x, g, e0, sd, wd: k2(ag(k1(x, g)), e0, sd, wd)),
        rep=rt.compile(lambda x, g, e0, sd, wd: k2(k1(x, g), e0, sd, wd)),
        ag_rec=rt.compile(lambda t: ag(t)), ag_x=rt.compile(lambda t: ag(t)), ag_xr=rt.compile(lambda t: ag(t)),
        rs_x=rt.compile(lambda t: rs(t)), rs_xt=rt.compile(lambda t: rs(t)),
        map_ws=rt.compile(lambda x, tw, tid, w: W.wstat_inputs(x, tw, tid, w, es, PR)[5:]),
        router_map_ws=rt.compile(lambda x, g, w: W.wstat_inputs(x, *router(x, g), w, es, PR)[5:]),
        es_dr=rt.compile(lambda x, wgu, sgu, wdn, sdn, *t: kern_es(x, wgu, sgu, wdn, sdn, *t)[0]),
        ws_full=rt.compile(ws_full), composed=rt.compile(composed),
        base=rt.compile(lambda x, tw, tid, w: rs(ws_full(x, tw, tid, w))),
        base_r=rt.compile(lambda x, g, w: rs(ws_full(x, *router(x, g), w))),
    )
    tok = torch.ones(16, 128, dtype=torch.bfloat16).to(dev)
    sync_f = rt.compile(lambda t: fc.all_reduce(t, "sum", wg))

    def sync():
        return sync_f(tok)

    def cpu(o):
        return tuple(t.cpu() for t in o) if isinstance(o, (tuple, list)) else o.cpu()

    # ---- 1. self-tests
    rec_g, e2e_tabs = {}, {}
    if "selftest" not in skip:
        for s in sets:
            L, r = s
            g, gt = Wt[L]["gate"], Wt[L]["gt_d"]
            beat(f"self-test k1 {lab[s]['set']}")
            dev_out = device_step(f"k1 records {lab[s]['set']}", lambda: dict(
                own=cpu(F["k1_s"](Xo[r], gt)), rec=cpu(F["rec"](Xo[r], gt)), rep=cpu(F["k1_r"](Xd[r], gt)),
                xo=cpu(F["router_own"](Xo[r], Wt[L]["gate_d"])), xa=cpu(F["xla_router"](Xd[r], Wt[L]["gate_d"]))))
            if dev_out is None:
                bad.add("k1")
                continue
            rec_g[s] = dev_out["rec"]
            hs = hashlib.sha256(dev_out["rec"].numpy().tobytes()).hexdigest()
            hall = [None] * world
            dist.all_gather_object(hall, hs)

            def one_k1(d=dev_out, hall=hall, r=r, g=g):
                tw_o, tid_o = P.unpack_records(d["own"])
                tw_g, tid_g = P.unpack_records(d["rec"])
                xw_o, xid_o = d["xo"][0], d["xo"][1].long()
                xw_a, xid_a = d["xa"][0], d["xa"][1].long()
                nt_o, gap_o, nd_o = tie_check(X[r][rank * S:(rank + 1) * S], g, tid_o, xid_o)
                nt_a, gap_a, nd_a = tie_check(X[r], g, tid_g, xid_a)
                same = (tid_g == xid_a).all(1)
                return dict(own_rows_differ=nd_o, own_non_tie=nt_o, own_gap_max=gap_o, full_rows_differ=nd_a,
                            full_non_tie=nt_a, full_gap_max=gap_a,
                            w_maxabs=float((tw_g[same] - xw_a[same]).abs().max()) if bool(same.any()) else 0.0,
                            own_vs_gathered_rows=int((d["rec"][rank * S:(rank + 1) * S] != d["own"]).any(1).sum()),
                            rep_vs_gathered_rows=int((d["rep"] != d["rec"]).any(1).sum()),
                            hash_mismatch=float(len(set(hall)) != 1))

            if not check("k1", lab[s]["set"], one_k1, lambda m: m["own_non_tie"] == 0 and m["full_non_tie"] == 0
                         and m["w_maxabs"] < TOL_W and m["own_vs_gathered_rows"] == 0
                         and m["rep_vs_gathered_rows"] == 0 and m["hash_mismatch"] == 0):
                bad.add("k1")
        # K2 on records from torch routes
        cases = [(lab[s]["set"], routes[s], NMB) for s in sets]
        for i, case in enumerate(("uniform", "padded", "none")):
            cases.append((f"T={T} {case}", E.self_test_routing(T, EL, es, case, seed=550 + i), NMB))
        cases.append((f"T={T} all", E.self_test_routing(T, EL, es, "all", seed=555), NMB_ALL))
        for key, (tw, tid), nmb in cases:
            beat(f"self-test k2 {key}")

            def one_k2(tw=tw, tid=tid, nmb=nmb):
                rec = P.pack_records(tw, tid)
                sd = sd648 if nmb == NMB_ALL else sd_d
                o = cpu(F["k2_648" if nmb == NMB_ALL else "k2"](rec.to(dev), e0_d, sd, wd_d))
                got = dict(zip(NAMES, o), sdim=torch.zeros(1, nmb, dtype=torch.int32))
                ref, aux = P.prep_tables_ref(rec, es, EL, world=world, nmb=nmb, aux=True)
                et, st = E.esplit_tables(E.local_affinities(tw.float(), tid, es, EL), world=world, nmb=nmb)
                dr = P.tables_equal(got, ref)
                de = P.tables_equal(got, et)
                return dict(tables_vs_ref=sum(v is not None for v in dr.values()),
                            tables_vs_esplit=sum(v is not None for v in de.values()),
                            lh_vs_ref=float(not torch.equal(got["LH"].flatten().long(), aux["LH"])),
                            stage_overflow=float(st.get("stage_overflow", 0)))

            if not check("k2_routes", key, one_k2, lambda m: m["tables_vs_ref"] == 0 and m["tables_vs_esplit"] == 0
                         and m["lh_vs_ref"] == 0):
                bad.add("k2")
        # e2e tables (K1 -> AG -> K2 on the device) vs the emulation of the gathered records
        for s in sets:
            if s not in rec_g or "k1" in bad or "k2" in bad:
                continue
            L, r = s
            beat(f"self-test e2e {lab[s]['set']}")
            o = device_step(f"e2e {lab[s]['set']}", lambda: cpu(F["e2e_a"](Xo[r], Wt[L]["gt_d"], e0_d, sd_d, wd_d)))
            if o is None:
                bad.add("k2")
                continue
            e2e_tabs[s] = o

            def one_e2e(o=o, s=s):
                got = dict(zip(NAMES, o), sdim=torch.zeros(1, NMB, dtype=torch.int32))
                ref = P.prep_tables_ref(rec_g[s], es, EL, world=world, nmb=NMB)
                return dict(tables_vs_ref=sum(v is not None for v in P.tables_equal(got, ref).values()))

            if not check("e2e", lab[s]["set"], one_e2e, lambda m: m["tables_vs_ref"] == 0):
                bad.add("k2")
        # es_dr on the device tables == on host tables of the same routes
        for s in [x for x in sets if x in (sets[0], sets[-1])]:
            if s not in e2e_tabs:
                continue
            L, r = s
            beat(f"self-test es_tables {lab[s]['set']}")

            def one_est(s=s, L=L, r=r):
                tw_g, tid_g = P.unpack_records(rec_g[s])
                ht, _ = E.esplit_tables(E.local_affinities(tw_g, tid_g, es, EL), world=world, nmb=NMB)
                y_dev = F["es_dr"](Xd[r], *Wt[L]["pc"], *(t.to(dev) for t in e2e_tabs[s][:6]), sd_d).cpu()
                y_host = F["es_dr"](Xd[r], *Wt[L]["pc"], *(ht[n].to(dev) for n in E.TABLE_NAMES[:6]), sd_d).cpu()
                a, b = E.routed_rows(y_dev, T, world), E.routed_rows(y_host, T, world)
                return dict(rows_differ=int((a != b).any(1).sum()), finite=float(bool(torch.isfinite(a.float()).all())))

            if not check("es_tables", lab[s]["set"], one_est, lambda m: m["rows_differ"] == 0):
                bad.add("es")
        # es_dr numerics in the new table format (world 1 layout; layer 1)
        Lt = layers[0]
        st_text = (layers[0], "text")
        es_cases = [(T, "uniform"), (T, "text", X["text"], *routes[st_text]), (512, "padded")]

        def one_es():
            r_ = E.es_self_test(Wt[Lt]["host"], Wt[Lt]["pc_host"], dev, "es_dr", es_cases, log=lambda *_: None,
                                tol_emul=ES_TOL, row_tol_emul=ES_ROW_TOL)
            return dict(rel_max=max(x["rel"] for x in r_), rel_fp32_max=max(x["rel_fp32"] for x in r_))

        beat("self-test es_dr")
        if not check("es_dr", f"L{Lt}", one_es, lambda m: m["rel_max"] < ES_TOL):
            bad.add("es")
        # composed vs the served path (the rank's rows after the RS)
        if not ({"k1", "k2", "es"} & bad):
            for s in sets:
                L, r = s
                beat(f"self-test composed {lab[s]['set']}")
                o = device_step(f"composed {lab[s]['set']}", lambda: (
                    F["composed"](Xo[r], Xd[r], Wt[L]["gt_d"], e0_d, sd_d, wd_d, *Wt[L]["pc"]).cpu(),
                    F["base"](Xd[r], tw_d[s], tid_d[s], Wt[L]["ws"]).cpu()))
                if o is None:
                    bad.add("composed")
                    continue

                def one_comp(o=o):
                    yc, yb = o[0][:S].float(), o[1].float()
                    return dict(rel=float((yc - yb).norm() / yb.norm().clamp_min(1e-30)),
                                finite=float(bool(torch.isfinite(yc).all())),
                                rows=float(o[0].shape[0]))

                if not check("composed", lab[s]["set"], one_comp,
                             lambda m: m["rel"] < TOL_COMPOSED and m["finite"] == 1 and m["rows"] == S + 2 * 128 // world):
                    bad.add("composed")
        if failures:
            B.row(name="selftest_failures", part="selftest", failures=failures, not_timed=sorted(bad))
        gc.collect()

    # ---- 2. timing
    x_ext = torch.randn(S + 16, H, generator=torch.Generator().manual_seed(7)).to(torch.bfloat16).to(dev)
    y_rs = torch.randn(T, H, generator=torch.Generator().manual_seed(8)).to(torch.bfloat16).to(dev)
    y_rst = torch.randn(T + 2 * 128, H, generator=torch.Generator().manual_seed(9)).to(torch.bfloat16).to(dev)
    rec_own0 = F["k1_s"](Xo["random"], Wt[layers[0]]["gt_d"]) if "k1" not in bad else rec_h[sets[0]][rank * S:
                                                                                                    (rank + 1) * S]
    rt.wait(rec_own0)

    def args_of(name, s):
        L, r = s
        return {
            "k1_s": lambda: (Xo[r], Wt[L]["gt_d"]), "k1_r": lambda: (Xd[r], Wt[L]["gt_d"]),
            "k2": lambda: (rec_h[s], e0_d, sd_d, wd_d), "k2_A": lambda: (rec_h[s], e0_d, sd_d, wd_d),
            "k2_AB": lambda: (rec_h[s], e0_d, sd_d, wd_d), "k2_nonz": lambda: (rec_h[s], e0_d, sd_d, wd_d),
            "e2e_a": lambda: (Xo[r], Wt[L]["gt_d"], e0_d, sd_d, wd_d),
            "rep": lambda: (Xd[r], Wt[L]["gt_d"], e0_d, sd_d, wd_d),
            "xla_router": lambda: (Xd[r], Wt[L]["gate_d"]),
            "map_ws": lambda: (Xd[r], tw_d[s], tid_d[s], Wt[L]["ws"]),
            "router_map_ws": lambda: (Xd[r], Wt[L]["gate_d"], Wt[L]["ws"]),
            "es_dr": lambda: (Xd[r], *Wt[L]["pc"], *htab_d[s], sd_d),
            "ws_full": lambda: (Xd[r], tw_d[s], tid_d[s], Wt[L]["ws"]),
            "composed": lambda: (Xo[r], Xd[r], Wt[L]["gt_d"], e0_d, sd_d, wd_d, *Wt[L]["pc"]),
            "base": lambda: (Xd[r], tw_d[s], tid_d[s], Wt[L]["ws"]),
            "base_r": lambda: (Xd[r], Wt[L]["gate_d"], Wt[L]["ws"]),
            "ag_rec": lambda: (rec_own0,), "ag_x": lambda: (Xo["random"],), "ag_xr": lambda: (x_ext,),
            "rs_x": lambda: (y_rs,), "rs_xt": lambda: (y_rst,),
        }[name]()

    order = ("composed", "base", "es_dr", "ws_full", "e2e_a", "k1_s", "ag_rec", "k2", "k2_nonz", "rs_x", "rs_xt",
             "ag_x", "ag_xr", "k2_A", "k2_AB", "rep", "k1_r", "xla_router", "map_ws", "router_map_ws", "base_r")
    only = [x for x in pack["regions"] if x] or list(order)
    for name in [x for x in order if x in only]:
        dep = ((name in K1_REGIONS and "k1" in bad) or (name in K2_REGIONS and "k2" in bad)
               or (name in ES_REGIONS and "es" in bad) or (name == "composed" and "composed" in bad))
        if dep:
            B.row(name=name, part="time", error="not timed: a self-test it depends on failed")
            continue
        ss = sets[:1] if name in SETS_ONE else sets
        B.run(name, F[name], [args_of(name, s) for s in ss], [lab[s] if name not in SETS_ONE else {} for s in ss],
              prof_ranks=list(range(world)) if name in ALL_RANK_REGIONS else None,
              sync=sync if name in COLL_REGIONS else None, T=T, EL=EL, nmb=NMB)
        gc.collect()
    B.barrier()
    if failures:
        raise RuntimeError(f"self-test failed (not timed: {sorted(bad)}): {failures}")


# ------------------------------------------------------------------------------------------- summary
def summarize(out_dir: Path) -> dict:
    rows = [json.loads(line) for line in (out_dir / ROWS_FILE).read_text().splitlines() if line.strip()] \
        if (out_dir / ROWS_FILE).exists() else []
    S = dict(lines=LINES, predictions=PRED, selftest=[], errors=[], regions={}, per_set={})
    for r in rows:
        if r.get("part") == "selftest" and r.get("name") != "routing_stats":
            S["selftest"].append({k: v for k, v in r.items() if k not in ("group", "time", "world")})
        if "error" in r:
            S["errors"].append(dict(name=r.get("name"), error=r["error"]))
        if r.get("part") == "time" and "us" in r:
            S["regions"].setdefault(r["name"], {})[r.get("set", "one")] = r["us"]
    S["selftest_ok"] = bool(S["selftest"]) and all(s.get("ok", True) for s in S["selftest"])
    reg = S["regions"]

    def get(name, st, rank):
        d = reg.get(name, {})
        v = d.get(st) if st in d else d.get("one")
        return None if not v else v.get(str(rank))

    sets = sorted({k for v in reg.values() for k in v if k != "one"})
    ranks = sorted({int(k) for v in reg.values() for d in v.values() for k in d})
    for st in sets:
        e = {}
        for rk in ranks:
            g = {n: get(n, st, rk) for n in reg}
            d = {n: v for n, v in g.items() if v is not None}
            if g.get("k1_s") is not None and g.get("k2") is not None and g.get("ag_xr") is not None \
                    and g.get("ag_x") is not None:
                d["e2e_b_derived"] = round(g["k1_s"] + g["ag_xr"] - g["ag_x"] + g["k2"], 2)
            if g.get("k2") is not None and g.get("k2_nonz") is not None:
                d["nonzero_cost_derived"] = round(g["k2"] - g["k2_nonz"], 2)
            if g.get("composed") is not None and g.get("base") is not None:
                d["composed_over_base"] = round(g["composed"] / g["base"], 4)
            if g.get("composed") is not None and g.get("ws_full") is not None:
                d["composed_over_ws_full"] = round(g["composed"] / g["ws_full"], 4)
            if g.get("composed") is not None and g.get("base_r") is not None:
                d["composed_over_base_r"] = round(g["composed"] / g["base_r"], 4)
            if g.get("xla_router") is not None and g.get("base") is not None:
                d["router_plus_base_derived"] = round(g["xla_router"] + g["base"], 2)
            if d:
                e[str(rk)] = d
        S["per_set"][st] = e
    # slowest rank per set (composed), and the verdicts
    slow = {}
    for st in sets:
        c = reg.get("composed", {}).get(st) or {}
        if c:
            rk = max(c, key=lambda k: c[k] if c[k] is not None else -1)
            slow[st] = dict(rank=int(rk), composed_us=c[rk])
    S["slowest_rank_composed"] = slow
    hr, hs = str(LINES["headline_rank"]), LINES["headline_set"]
    ratio = S["per_set"].get(hs, {}).get(hr, {}).get("composed_over_base")
    S["headline"] = dict(rank=int(hr), set=hs, composed_over_base=ratio,
                         verdict=None if ratio is None else "GO" if ratio <= LINES["go_ratio"]
                         else "KILL" if ratio > LINES["kill_ratio"] else "PARK")
    worst = None
    for st in sets:
        for rk, d in S["per_set"][st].items():
            if "composed_over_base" in d and (worst is None or d["composed_over_base"] > worst[2]):
                worst = (st, rk, d["composed_over_base"])
    S["worst_composed_over_base"] = worst
    e2e = [d.get("e2e_a") for st in sets for rk, d in S["per_set"][st].items() if rk in ("0", hr)]
    k2v = [d.get("k2") for st in sets for rk, d in S["per_set"][st].items() if rk in ("0", hr)]
    if e2e and all(v is not None for v in e2e):
        S["plan55_line"] = ("kill" if max(e2e) > LINES["kill_e2e_us"] or (k2v and max(v for v in k2v if v) >
                                                                         LINES["kill_k2_us"])
                            else "go" if max(e2e) <= LINES["go_e2e_us"] else "between go and kill")
        S["e2e_a_max_us"] = max(e2e)
    return S


def print_summary(S: dict) -> None:
    print(f"== plan 55 J1: self-tests ok {S.get('selftest_ok')}", flush=True)
    for st, e in S.get("per_set", {}).items():
        for rk, d in e.items():
            print(f"   {st:12s} r{rk:>2s}: " + ", ".join(f"{k}={v}" for k, v in d.items()), flush=True)
    for k in ("headline", "worst_composed_over_base", "slowest_rank_composed", "plan55_line", "e2e_a_max_us"):
        if k in S:
            print(f"   {k}: {S[k]}", flush=True)
    for e in S.get("errors", []):
        print(f"   ERROR {e}", flush=True)
    print("P55_SUMMARY " + json.dumps({k: S.get(k) for k in ("selftest_ok", "headline", "plan55_line",
                                                              "e2e_a_max_us", "worst_composed_over_base")},
                                      default=str), flush=True)


# ------------------------------------------------------------------------------------------- driver
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layers", default="1,40")
    ap.add_argument("--model-dir", default=os.environ.get("QWEN_MODEL_DIR", "/model"))
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--stall", type=float, default=1500.0)
    ap.add_argument("--deadline", type=float, default=9600.0, help="seconds after the spawn: stop the group")
    ap.add_argument("--prof-ranks", default="0,8")
    ap.add_argument("--regions", default="", help="comma list (default: all)")
    ap.add_argument("--skip", default="", help="comma list: selftest")
    ap.add_argument("--summarize", default=None, help="only summarize the rows in this directory")
    a = ap.parse_args()
    if a.summarize:
        print_summary(summarize(Path(a.summarize)))
        return 0
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import text_proxy_rows

    out = common.out_dir()
    cores = common.job_cores(WORLD)
    print(json.dumps(dict(probe="p55", cores=cores, chips=common.chip_layout(cores), args=vars(a), lines=LINES,
                          predictions=PRED, env=common.env_meta())), flush=True)
    x_path = Path(common.fresh_tmp("p55_x_")) / "x.pt"
    torch.save(text_proxy_rows(a.model_dir, T).contiguous(), x_path)
    hb = Path(common.fresh_tmp("hb_p55_"))
    pack = dict(hb=str(hb), out=str(out / ROWS_FILE), iters=a.iters, warm=a.warm, label="p55_ep16", cores=cores,
                x_path=str(x_path), model_dir=a.model_dir, layers=[int(v) for v in a.layers.split(",") if v],
                prof_ranks=[int(v) for v in a.prof_ranks.split(",") if v], regions=a.regions.split(","),
                skip=[v for v in a.skip.split(",") if v])
    t = time.time()
    rc = common.spawn_watched(rank_main, cores, pack, hb, a.stall, "p55_ep16", deadline_s=a.deadline)
    print(f"[p55] rc={rc} after {time.time() - t:.0f} s", flush=True)
    S = summarize(out)
    (out / SUMMARY_FILE).write_text(json.dumps(S, indent=1, default=str))
    print_summary(S)
    print(f"P55_EXIT {rc}", flush=True)
    return rc


if __name__ == "__main__":
    common.main_guard(main)
