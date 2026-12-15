"""Track 2C 16-core (4-chip, EP16) Trainium2 microbenchmark + accuracy self-test for Clean-Slate Prefill MoE V2.

Compares served `es_dr` (`fp8_esplit_pd`: S/M split, BF16 AG + rec AG, row-major weights, 5 identity matmuls)
against Track 2C `v2_fp8` (`fp8_prefill_v2`: single-AG packed FP8+routes dispatch, unified BF16 buffer,
3-bucket M2/S1/HotRes lockstep weight-reusing schedule, partition-major dual-queue weights, step-2 FP8
transposes, fused PSUM SwiGLU) at served prefill shape `T = 8192 (4 x 2048), EP16 (E_L = 32, H = 2560, I = 640)`.

Usage (in Trainium2 task image on 4 chips / 16 LNC2 cores):
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_prefill_v2
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_prefill_v2 --layers 1,15,40 --iters 20
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_prefill_v2 --synthetic --layers 1
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_prefill_v2 --summarize <out_dir>

Neuron SDK 2.33 / Trainium2 bench discipline:
  - One process per LNC2 logical core (16 ranks across 4 chips), gloo world, in-graph functional collectives.
  - NRT `system_profile` only (NEVER NTFF, NEVER `NEURON_RT_ENABLE_DGE_NOTIFICATIONS=1`, NEVER `/dev/shm`).
  - Fresh temp dir per rank (`common.fresh_tmp`) for `neuronx-cc` cwd and profile export.
  - Heartbeat watchdog (`common.spawn_watched`, `--stall`) and `--deadline`.
  - Tiny device all-reduce `sync` queued immediately before every collective region to absorb gloo barrier skew (B16).
  - Full startup accuracy self-test across ALL 16 ranks before ANY timing, including a 3-repeat determinism &
    corruption check on `composed_v2` (verifying ZERO B05 / j298 collective clobber) and Plan 62 `k2_v2_d` skew test.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import statistics
import time
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common

H = 2560
I = 640
T = 8192
WORLD = 16
EL = 32
N_LAYERS = 48
ROWS_FILE = "v2_rows.jsonl"
SUMMARY_FILE = "v2_summary.json"
J148_PATH = Path(__file__).resolve().parent / "probe_pd" / "routes_j148_real_u16.bin.gz"

TOL_W = 1e-4
TIE_REL = 2e-5
V2_TOL = 1e-2
V2_ROW_TOL = 0.10
REF_FP32_TOL = 0.08
COMPOSED_TOL = 1.5e-2
COMPOSED_ROW_TOL = 0.12

ALL_RANK_REGIONS = ("es_dr", "v2_fp8", "v2_bf16", "v2_fp8_r1", "composed_es_dr", "composed_v2", "composed_v2_bf16")
COLL_REGIONS = ("ag_pkt", "ag_x", "ag_rec", "rs_buf", "rs_xt", "composed_es_dr", "composed_v2", "composed_v2_bf16")
ONE_SET_REGIONS = ("ag_pkt", "ag_x", "ag_rec", "rs_buf", "rs_xt", "k1_v2", "k1_old")
ABLATE_REGIONS = ("v2_dma", "v2_dma_w", "v2_pe")
ALL_REGIONS = (
    "k1_v2", "k1_old", "ag_pkt", "ag_x", "ag_rec", "rs_buf", "rs_xt",
    "k2_v2", "k2_old",
    "es_dr", "v2_fp8", "v2_bf16", "v2_fp8_r1", "v2_dma", "v2_dma_w", "v2_pe",
    "composed_es_dr", "composed_v2", "composed_v2_bf16",
)


# ------------------------------------------------------------------------------------------- routing helpers
def load_j148_ids(layer: int, n_rows: int = T):
    import numpy as np
    import torch

    with gzip.open(J148_PATH, "rb") as f:
        arr = np.frombuffer(f.read(), dtype=np.uint16).reshape(N_LAYERS, 416, 10)
    reps = (n_rows + 415) // 416
    return torch.from_numpy(np.tile(arr[layer % N_LAYERS], (reps, 1))[:n_rows].astype(np.int64))


def synthetic_moe_host(layer: int, rank: int, world: int = WORLD):
    """Deterministic checkpoint-format FP8 MoE dict for `--synthetic` runs (no model checkpoint needed)."""
    import torch
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M

    el = M.N_EXPERTS // world
    es = rank * el
    g_gate = torch.Generator().manual_seed(1000 + layer)
    gate = (torch.randn(M.N_EXPERTS, H, generator=g_gate) * 0.05).to(torch.bfloat16)
    g = torch.Generator().manual_seed(20000 + 97 * layer + rank)
    f8 = torch.float8_e4m3fn
    w_gu = (torch.randn(el, H, 2, I, generator=g) * 0.5).clamp(-240, 240).to(f8)
    w_gu_s = (0.01 + 0.02 * torch.rand(el, H // 128, 2, I // 128, generator=g)).float()
    w_down = (torch.randn(el, I, H, generator=g) * 0.5).clamp(-240, 240).to(f8)
    w_down_s = (0.01 + 0.02 * torch.rand(el, I // 128, H // 128, generator=g)).float()
    return dict(gate=gate, expert_start=es, w_gu=w_gu, w_gu_s=w_gu_s, w_down=w_down, w_down_s=w_down_s)


def make_routing_set(kind: str, layer: int, x_mat, gate, es: int, el: int):
    """Return `(x_use [T, H] BF16, topk_w [T, 10] fp32, topk_ids [T, 10] int64)` for one benchmark set."""
    import torch
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit as E

    if kind in ("uniform", "text"):
        tw, tid, _ = M.moe_router_torch_topk_first(x_mat.float(), gate.float())
        return x_mat, tw.float(), tid.long()
    if kind in ("skew", "hot"):
        # Deterministic world-consistent skew/hot routes anchored on rank 8 (or rank 0) hot experts
        tw, tid = E.self_test_routing(x_mat.shape[0], el, 8 * el, kind, seed=100 + layer)
        return x_mat, tw.float(), tid.long()
    if kind == "j148":
        tid = load_j148_ids(layer, x_mat.shape[0])
        g = torch.Generator().manual_seed(500 + layer)
        tw = torch.softmax(torch.randn(x_mat.shape[0], M.TOP_K, generator=g), dim=-1).float()
        return x_mat, tw, tid
    raise ValueError(f"unknown routing set {kind!r}")


def tie_check(xrows, gate, tid, rid) -> tuple[int, float, int]:
    import torch

    rows = (tid != rid).any(1).nonzero().flatten()
    if not len(rows):
        return 0, 0.0, 0
    lg = xrows[rows].float() @ gate.float().t()
    a, b = lg.gather(1, tid[rows].long()), lg.gather(1, rid[rows].long())
    gap = (a - b).abs().max(1).values / b.abs().max(1).values.clamp_min(1e-30)
    return int((gap > TIE_REL).sum()), float(gap.max()), int(len(rows))


def _rel(a, b) -> float:
    af, bf = a.float(), b.float()
    return float((af - bf).norm() / bf.norm().clamp_min(1e-30))


def _row_max(a, b) -> float:
    af, bf = a.float(), b.float()
    bn = bf.norm(dim=1)
    live = bn > 1e-12
    if not bool(live.any()):
        return 0.0
    return float(((af[live] - bf[live]).norm(dim=1) / bn[live]).max())


# ------------------------------------------------------------------------------------------- Sweep (NRT system_profile)
class Sweep:
    """Compiled region sweeper over argument sets with NRT system_profile timing (matches bench_moe_prep.Sweep)."""

    def __init__(self, rank, world, beat, out_path, iters, warm, label, cores, prof_ranks):
        import torch
        import torch.distributed as dist

        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

        self.torch, self.dist, self.rt = torch, dist, rt
        self.rank, self.world, self.beat, self.out = rank, world, beat, Path(out_path)
        self.iters, self.warm, self.label, self.cores, self.prof_ranks = iters, warm, label, cores, prof_ranks

    def barrier(self):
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
            print("ROW " + json.dumps(r, default=str)[:1600], flush=True)

    def run(self, name: str, f, arg_sets: list, labels: list, prof_ranks=None, sync=None, **meta):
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
            try:
                rt.wait(call(args))
            except Exception as e:  # noqa: BLE001
                ok, err = False, f"{type(e).__name__}: {str(e)[:800]}"
            if not self.agree(ok):
                errs = [None] * self.world
                self.dist.all_gather_object(errs, err)
                first_err = next((e for e in errs if e), "another rank failed")
                self.row(name=name, part="time", error=first_err,
                         errors={str(i): e for i, e in enumerate(errs) if e}, **meta)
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
            prof = Path(common.fresh_tmp("v2_prof_"))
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
                    raise RuntimeError(f"{len(execs)} executions in profile is not a multiple of {n}")
                k = len(execs) // n
                k0 = 1 if sync is not None else 0
                if k <= k0:
                    raise RuntimeError(f"{k} executions per call with sync")
                mine = []
                for s in range(len(arg_sets)):
                    per = [execs[(s * self.iters + c) * k:(s * self.iters + c + 1) * k] for c in range(self.iters)]
                    calls = sorted(sum(ms for _, ms in e[k0:]) for e in per)
                    d = dict(us=round(1e3 * statistics.median(calls), 2), min_us=round(1e3 * calls[0], 2),
                             p90_us=round(1e3 * calls[int(0.9 * (self.iters - 1))], 2), launches=k - k0)
                    if k0:
                        d.update(sync_us=round(1e3 * statistics.median(e[0][1] for e in per), 2))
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
            us_map = {r: v.get("us") for r, v in per.items() if isinstance(v, dict) and v.get("us") is not None}
            row = dict(name=name, part="time", compile_s=compile_s, iters=self.iters, **lab, **meta,
                       us=us_map, max_us=round(max(us_map.values()), 2) if us_map else None,
                       med_us=round(statistics.median(us_map.values()), 2) if us_map else None, ranks=per)
            self.row(**row)
            rows.append(row)
        self.barrier()
        return rows


# ------------------------------------------------------------------------------------------- rank main
def rank_main(rank: int, world: int, pack: dict) -> None:
    beat = common.Beat(pack["hb"], rank)
    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import p0a

    torch, dist, rt, wg, dev = p0a._setup_rank(rank, "v2moe")
    torch._dynamo.config.cache_size_limit = 4096
    torch._dynamo.config.accumulated_recompile_limit = 1 << 20
    import torch.distributed._functional_collectives as fc

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit as E
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v2 as V2
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep as P

    label = pack["label"]
    B = Sweep(rank, world, beat, pack["out"], pack["iters"], pack["warm"], label, pack["cores"], pack["prof_ranks"])
    S = T // world
    layers = pack["layers"]
    routings = pack["routings"]
    skip = set(pack["skip"])
    want_regions = set(pack["regions"]) if pack["regions"] else set(ALL_REGIONS)
    failures, bad = [], set()

    def check(tag, key, fn, crit, **extra):
        err = None
        try:
            r = fn()
        except Exception as e:  # noqa: BLE001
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
        out, err = None, None
        try:
            out = fn()
            if out is not None:
                rt.wait(out)
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:900]}"
            print(f"[r{rank}] {what}: {err}", flush=True)
        ok = B.agree(err is None)
        if not ok:
            errs = [None] * world
            dist.all_gather_object(errs, err)
            err_map = {str(i): e for i, e in enumerate(errs) if e}
            first_err = next(iter(err_map.values()), "another rank failed")
            B.row(name=f"device_step_{what}", part="selftest", ok=False, rank0_error=err, errors=err_map)
            failures.append(f"device step {what}: {first_err}")
        return out if ok else None

    # ---- 1. Load weights (real checkpoint or synthetic) in both es_dr (r1) and V2 (partition-major) layouts
    Wt = {}
    for L in layers:
        beat(f"load weights L{L}")
        if pack["synthetic"]:
            host = synthetic_moe_host(L, rank, world)
        else:
            from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import load_moe
            host = load_moe(pack["model_dir"], L, rank, world=world, ep=world)
        v2_dev, pc_host = V2.v2_pc_device(host, dev, wlay="v2")
        r1_dev = tuple(t.to(dev) for t in V2.v2_pc_forms(pc_host, wlay="r1"))
        gate = host["gate"].to(torch.bfloat16)
        Wt[L] = dict(host=host, pc_host=pc_host, v2=v2_dev, r1=r1_dev,
                     gate=gate, gate_d=gate.to(dev), gt_d=P.gate_t(gate).to(dev))

    es, el = int(Wt[layers[0]]["host"]["expert_start"]), Wt[layers[0]]["host"]["w_gu"].shape[0]
    e0_d = torch.tensor([[es]], dtype=torch.int32).to(dev)
    live_all_d = torch.ones((T, 1), dtype=torch.float32, device=dev)
    live_all_h = torch.ones(T, dtype=torch.float32)

    # ---- 2. Inputs & routing sets
    x_rand = torch.randn(T, H, generator=torch.Generator().manual_seed(T)).to(torch.bfloat16)
    x_text = torch.load(pack["x_path"])[:T].contiguous() if pack["x_path"] else x_rand
    sets = [(L, r) for L in layers for r in routings]
    lab = {s: dict(layer=s[0], routing=s[1], set=f"L{s[0]} {s[1]}") for s in sets}

    beat("build host routes & tables")
    X_set, routes = {}, {}
    for s in sets:
        L, r = s
        x_base = x_text if r in ("text", "j148") else x_rand
        x_u, tw, tid = make_routing_set(r, L, x_base, Wt[L]["gate"], es, el)
        X_set[s] = x_u
        routes[s] = (tw, tid)

    # Determine joint NMB covering all sets across all 16 ranks
    need_es = max(E.esplit_tables(E.local_affinities(*routes[s], es, el), world=world)[1]["stage_nmb"] for s in sets)
    need_v2 = max(V2.v2_tables(E.local_affinities(*routes[s], es, el), world=world)[1]["stage_nmb"] for s in sets)
    need_t = torch.tensor([float(max(need_es, need_v2, V2.nmb(T, el)))])
    dist.all_reduce(need_t, op=dist.ReduceOp.MAX)
    NMB = int(need_t.item())

    es_tabs, v2_tabs, pkt_h, rec_h = {}, {}, {}, {}
    for s in sets:
        tw, tid = routes[s]
        pkt_s = V2.pack_x8_routes_ref(X_set[s], tw, tid)
        _, _, _, tw_eff = V2.unpack_x8_routes_ref(pkt_s, H)
        pkt_h[s] = pkt_s
        rec_h[s] = P.pack_records(tw, tid)
        es_tabs[s] = E.esplit_tables(E.local_affinities(tw, tid, es, el), world=world, nmb=NMB)
        v2_tabs[s] = V2.v2_tables(E.local_affinities(tw_eff, tid, es, el), world=world, nmb_=NMB)

    # Record per-rank routing & DMA byte stats (es_dr vs v2_fp8)
    stats_local = {}
    for s in sets:
        st_e, st_v = es_tabs[s][1], v2_tabs[s][1]
        be = E.stats_bytes(st_e, H, I)
        bv = V2.v2_stats_bytes(st_v, H, I, x_mode="fp8")
        stats_local[lab[s]["set"]] = dict(
            es_blocks=st_e["positions"] * 2,
            es_wloads=st_e["positions"],
            es_mb=round(max(b["total"] for b in be) / 1e6, 2),
            v2_blocks=st_v["blocks_per_core"],
            v2_wloads=st_v["weight_loads_per_core"],
            v2_mb=round(max(b["total"] for b in bv) / 1e6, 2),
            v2_m2=st_v["n_m2_c"],
            v2_s1=st_v["n_s1_c"],
            v2_hot=st_v["n_hot"],
            v2_hot_blks=st_v["hot_blks_per_core"],
            local_pairs=st_v["local_assignments"],
        )
    st_all = [None] * world
    dist.all_gather_object(st_all, stats_local)
    B.row(name="routing_stats", part="selftest", nmb=NMB, per_rank=st_all)

    # Device copies of inputs & host tables
    Xd = {s: X_set[s].to(dev) for s in sets}
    Xo = {s: X_set[s][rank * S:(rank + 1) * S].contiguous().to(dev) for s in sets}
    Pktd = {s: pkt_h[s].to(dev) for s in sets}
    Recd = {s: rec_h[s].to(dev) for s in sets}
    es_htab_d = {s: tuple(es_tabs[s][0][n].to(dev) for n in E.TABLE_NAMES[:6]) for s in sets}
    v2_htab_d = {s: tuple(v2_tabs[s][0][n].to(dev) for n in V2.TABLE_NAMES) for s in sets}
    sdim_d = torch.zeros(1, NMB, dtype=torch.int32, device=dev)
    wd_d = torch.zeros(world, el, dtype=torch.int32, device=dev)
    LAY_OLD = P.layout(T, el, world, NMB)
    sd_old_d, wd_old_d = P.shape_args(LAY_OLD, dev)

    # ---- 3. Kernel & collective wrappers
    kern_es = E._KERNELS["es_dr"][E.NPROG]
    kern_v2 = {k: V2._KERNELS[k][V2.NPROG] for k in V2.VARIANTS}
    kern_k1v2 = V2._KERNELS["k1_v2"][V2.NPROG]
    kern_k2v2 = {k: V2._KERNELS[k][V2.NPROG] for k in ("k2_v2", "k2_v2_d", "k2_v2_rec")}

    def ag(t):
        return fc.all_gather_tensor(t, 0, wg)

    def rs(t):
        return fc.reduce_scatter_tensor(t, "sum", 0, wg)

    # Tiny sync all-reduce for collective regions (B16; shape matches bench_moe_prep.py)
    sync_buf = torch.ones((16, 128), dtype=torch.bfloat16, device=dev)
    sync_fn = rt.compile(lambda z: fc.all_reduce(z, "sum", wg))
    rt.wait(sync_fn(sync_buf))
    B.barrier()

    def do_sync():
        return sync_fn(sync_buf)

    # Compiled region builders
    fn_k1_v2 = rt.compile(lambda x_own, gt: kern_k1v2(x_own, gt))
    fn_k1_old = rt.compile(lambda x_own, gt: P.route_records(x_own, gt))
    fn_k2_v2 = rt.compile(lambda pkt, lv, e0, sd, wd: kern_k2v2["k2_v2"](pkt, lv, e0, sd, wd))
    fn_k2_v2_d = rt.compile(lambda pkt, lv, e0, sd, wd: kern_k2v2["k2_v2_d"](pkt, lv, e0, sd, wd))
    fn_k2_v2_rec = rt.compile(lambda rec, lv, e0, sd, wd: kern_k2v2["k2_v2_rec"](rec, lv, e0, sd, wd))
    fn_k2_old = rt.compile(lambda rec, e0, sd, wd: tuple(P.prep_tables(rec, e0, sd, wd, "k2")[n]
                                                         for n in ("hdr", "idx", "tt", "zt", "mt", "cnt", "LH")))
    fn_es_dr = rt.compile(lambda x, wg_, cg_, wd_, cd_, h, ix, tt, zt, mt, cnt, sd:
                          kern_es(x, wg_, cg_, wd_, cd_, h, ix, tt, zt, mt, cnt, sd)[0])
    fn_v2 = {
        v: rt.compile(lambda x, wg_, cg_, wd_, cd_, m2, s1, hm, bk, tt, zt, mt, cnt, sd, _v=v:
                      kern_v2[_v](x, wg_, cg_, wd_, cd_, m2, s1, hm, bk, tt, zt, mt, cnt, sd))
        for v in V2.VARIANTS
    }
    fn_ag = rt.compile(lambda t: ag(t))
    fn_rs_buf = rt.compile(lambda buf: rs(buf[:T + 256])[:S])
    fn_rs_xt = rt.compile(lambda out: rs(out)[:S])

    # B05 / j298 safe composed regions:
    # - es_dr & v2_bf16 need 2 all-gathers (x + rec), so ag(x) runs as a separate region before the MoE region
    #   (exact served engine boundary; Sweep sums both regions' device times fairly!).
    # - v2_fp8 packs FP8 x + routes into ONE packet, so the ENTIRE layer runs in ONE region (1 AG + 1 RS, pkt dead before RS)!
    def _composed_es_dr_body(x_own, x_all, gt, wg_, cg_, wd_, cd_, e0, sd, wd):
        rec_g = ag(P.route_records(x_own, gt))
        t = P.prep_tables(rec_g, e0, sd, wd, "k2")
        out = kern_es(x_all, wg_, cg_, wd_, cd_, t["hdr"], t["idx"], t["tt"], t["zt"], t["mt"], t["cnt"], sd)[0]
        return rs(out)[:S]

    def _composed_v2(x_own, gt, lv, wg_, cg_, wd_, cd_, e0, sd, wd):
        pkt_all = ag(kern_k1v2(x_own, gt))
        m2, s1, hm, bk, tt, zt, mt, cnt, _ = kern_k2v2["k2_v2"](pkt_all, lv, e0, sd, wd)
        buf = kern_v2["v2_fp8_r1"](pkt_all, wg_, cg_, wd_, cd_, m2, s1, hm, bk, tt, zt, mt, cnt, sd)
        return rs(buf[:T + 256])[:S]

    def _composed_v2_bf16_body(x_own, x_all, gt, lv, wg_, cg_, wd_, cd_, e0, sd, wd):
        rec_g = ag(P.route_records(x_own, gt))
        m2, s1, hm, bk, tt, zt, mt, cnt, _ = kern_k2v2["k2_v2_rec"](rec_g, lv, e0, sd, wd)
        buf = kern_v2["v2_bf16_r1"](x_all, wg_, cg_, wd_, cd_, m2, s1, hm, bk, tt, zt, mt, cnt, sd)
        return rs(buf[:T + 256])[:S]

    fn_comp_es_body = rt.compile(_composed_es_dr_body)
    fn_comp_v2 = rt.compile(_composed_v2)
    fn_comp_v2_bf16_body = rt.compile(_composed_v2_bf16_body)

    def fn_comp_es(x_own, gt, wg_, cg_, wd_, cd_, e0, sd, wd):
        x_all = fn_ag(x_own)
        return fn_comp_es_body(x_own, x_all, gt, wg_, cg_, wd_, cd_, e0, sd, wd)

    def fn_comp_v2_bf16(x_own, gt, lv, wg_, cg_, wd_, cd_, e0, sd, wd):
        x_all = fn_ag(x_own)
        return fn_comp_v2_bf16_body(x_own, x_all, gt, lv, wg_, cg_, wd_, cd_, e0, sd, wd)

    # ---- 4. STARTUP ACCURACY SELF-TESTS (on ALL 16 ranks before ANY timing!)
    if "selftest" not in skip:
        s0 = sets[0]
        L0 = s0[0]
        w0 = Wt[L0]

        # 4a. K1_v2 self-test (packet packing, zero NaN/Inf, router IDs/weights, AG hash)
        beat("selftest: k1_v2")
        pkt_own_d = device_step("k1_v2", lambda: fn_k1_v2(Xo[s0], w0["gt_d"]))
        pkt_all_d = device_step("ag_pkt", lambda: fn_ag(pkt_own_d)) if pkt_own_d is not None else None
        if pkt_all_d is not None:
            pkt_all_h = pkt_all_d.cpu()
            xla_tw, xla_tid, _ = M.moe_router_torch_topk_first(X_set[s0].float(), w0["gate"].float())
            my_sha = hashlib.sha256(pkt_all_h.view(torch.uint8).numpy().tobytes()).hexdigest()
            all_sha = [None] * world
            dist.all_gather_object(all_sha, my_sha)
            n_hashes = len(set(all_sha))

            def _st_k1():
                bits = pkt_all_h.view(torch.uint16).to(torch.int32)
                nan_inf = int(((bits & 0x7F80) == 0x7F80).sum())
                qx, ax, ids, ws = V2.unpack_x8_routes_ref(pkt_all_h, H)
                ref_pkt = V2.pack_x8_routes_ref(X_set[s0], xla_tw, xla_tid)
                rqx, rax, _, _ = V2.unpack_x8_routes_ref(ref_pkt, H)
                non_tie, gap, ndiff = tie_check(X_set[s0], w0["gate"], ids, xla_tid)
                same = (ids == xla_tid).all(1)
                w_err = float((ws[same] - xla_tw[same].float()).abs().max()) if bool(same.any()) else 0.0
                return dict(nan_inf=nan_inf, qx_err=float((qx - rqx).abs().max()),
                            ax_err=float((ax - rax).abs().max()), non_tie=non_tie,
                            tie_gap=gap, ndiff=ndiff, w_err=w_err, hash_mismatch=float(n_hashes - 1))

            if not check("k1_v2", lab[s0]["set"], _st_k1,
                         lambda m: m["nan_inf"] == 0 and m["qx_err"] == 0 and m["ax_err"] == 0
                         and m["non_tie"] == 0 and m["w_err"] < TOL_W and m["hash_mismatch"] == 0):
                bad.update({"k1_v2", "k2_v2", "v2_fp8", "composed_v2"})

        # 4b. K2_v2 bitwise table self-test across ALL sets + Plan 62 skew test!
        beat("selftest: k2_v2")
        for s in sets:
            def _st_k2(s=s):
                outs = fn_k2_v2(Pktd[s], live_all_d, e0_d, sdim_d, wd_d)
                got = {n: outs[i].cpu() for i, n in enumerate(V2.TABLE_NAMES[:8])}
                want = v2_tabs[s][0]
                diff = P.tables_equal(got, want, names=V2.TABLE_NAMES[:8])
                n_bad = sum(1 for v in diff.values() if v is not None)
                return dict(n_bad=n_bad)

            if not check("k2_v2", lab[s]["set"], _st_k2, lambda m: m["n_bad"] == 0):
                bad.update({"k2_v2", "composed_v2"})

        # K2_v2_rec (BF16 mode) bitwise check on first set
        def _st_k2_rec():
            outs = fn_k2_v2_rec(Recd[s0], live_all_d, e0_d, sdim_d, wd_d)
            got = {n: outs[i].cpu() for i, n in enumerate(V2.TABLE_NAMES[:8])}
            want, _ = V2.v2_tables(E.local_affinities(*routes[s0], es, el), world=world, nmb_=NMB)
            diff = P.tables_equal(got, want, names=V2.TABLE_NAMES[:8])
            return dict(n_bad=sum(1 for v in diff.values() if v is not None))

        if not check("k2_v2_rec", lab[s0]["set"], _st_k2_rec, lambda m: m["n_bad"] == 0):
            bad.update({"composed_v2_bf16"})

        # Plan 62 hand-off skew test: k2_v2_d -> v2_fp8_r1 == k2_v2 -> v2_fp8_r1 bitwise!
        beat("selftest: plan62 skew")
        def _st_skew():
            t_norm = fn_k2_v2(Pktd[s0], live_all_d, e0_d, sdim_d, wd_d)
            t_skew = fn_k2_v2_d(Pktd[s0], live_all_d, e0_d, sdim_d, wd_d)
            b_norm = fn_v2["v2_fp8_r1"](Pktd[s0], *w0["r1"], *t_norm[:8], sdim_d)[:T + 256].cpu()
            b_skew = fn_v2["v2_fp8_r1"](Pktd[s0], *w0["r1"], *t_skew[:8], sdim_d)[:T + 256].cpu()
            return dict(ne=0.0 if torch.equal(b_norm, b_skew) else 1.0)

        if not check("plan62_skew", lab[s0]["set"], _st_skew, lambda m: m["ne"] == 0):
            bad.update({"k2_v2", "composed_v2"})

        # 4c. Standalone V2 kernel accuracy self-test (`v2_fp8`, `v2_bf16`, `v2_fp8_r1`) on sets of L0
        beat("selftest: v2 kernels")
        for s in [st for st in sets if st[0] == L0]:
            tw, tid = routes[s]
            _, _, _, tw_eff = V2.unpack_x8_routes_ref(pkt_h[s], H)
            ref_v2 = V2.routed_v2_reference(X_set[s], tw_eff, tid, w0["pc_host"], es)
            ref_fp32 = M.routed_fp8_reference(X_set[s], tw, tid, w0["host"], es)
            dead = ref_v2.norm(dim=1) == 0

            b_v2 = fn_v2["v2_fp8"](Pktd[s], *w0["v2"], *v2_htab_d[s])[:T + 256].cpu()
            b_r1 = fn_v2["v2_fp8_r1"](Pktd[s], *w0["r1"], *v2_htab_d[s])[:T + 256].cpu()
            b_bf = fn_v2["v2_bf16"](Xd[s], *w0["v2"], *v2_htab_d[s])[:T + 256].cpu()
            g_v2 = E.routed_rows(b_v2, T, world).float()
            g_r1 = E.routed_rows(b_r1, T, world).float()
            g_bf = E.routed_rows(b_bf, T, world).float()

            def _st_kern(g_v2=g_v2, g_r1=g_r1, g_bf=g_bf, ref_v2=ref_v2, ref_fp32=ref_fp32, dead=dead):
                return dict(
                    rel_v2=_rel(g_v2, ref_v2),
                    row_v2=_row_max(g_v2, ref_v2),
                    rel_bf16=_rel(g_bf, ref_v2),
                    rel_fp32=_rel(g_v2, ref_fp32),
                    dead_max=float(g_v2[dead].abs().max()) if bool(dead.any()) else 0.0,
                    nonfinite=float((~torch.isfinite(g_v2)).sum()),
                    v2_vs_r1_ne=0.0 if torch.equal(g_v2, g_r1) else 1.0,
                )

            if not check("v2_kernel", lab[s]["set"], _st_kern,
                         lambda m: m["nonfinite"] == 0 and m["dead_max"] == 0 and m["v2_vs_r1_ne"] == 0
                         and m["rel_v2"] < V2_TOL and m["row_v2"] < V2_ROW_TOL
                         and m["rel_bf16"] < V2_TOL and m["rel_fp32"] < REF_FP32_TOL):
                bad.update({"v2_fp8", "v2_bf16", "v2_fp8_r1", "composed_v2"})

        # 4d. Full 16-rank composed self-test vs served es_dr + 3-repeat B05 / j298 corruption check!
        beat("selftest: composed_v2 vs composed_es_dr (B05 3-repeat)")
        for s in [st for st in sets if st[0] == L0 and st[1] in ("uniform", "text")][:2]:
            y_es = device_step(f"comp_es_{s[1]}",
                               lambda s=s: fn_comp_es(Xo[s], w0["gt_d"], *w0["r1"], e0_d, sd_old_d, wd_old_d))
            if y_es is None:
                bad.add("composed_es_dr")
                break
            y_v2_a = device_step(f"comp_v2_a_{s[1]}",
                                 lambda s=s: fn_comp_v2(Xo[s], w0["gt_d"], live_all_d, *w0["r1"], e0_d, sdim_d, wd_d))
            if y_v2_a is None:
                bad.add("composed_v2")
                break
            y_v2_b = device_step(f"comp_v2_b_{s[1]}",
                                 lambda s=s: fn_comp_v2(Xo[s], w0["gt_d"], live_all_d, *w0["r1"], e0_d, sdim_d, wd_d))
            y_v2_c = device_step(f"comp_v2_c_{s[1]}",
                                 lambda s=s: fn_comp_v2(Xo[s], w0["gt_d"], live_all_d, *w0["r1"], e0_d, sdim_d, wd_d)) \
                if y_v2_b is not None else None
            if y_v2_b is None or y_v2_c is None:
                bad.add("composed_v2")
                break
            ye, ya, yb, yc = y_es.cpu(), y_v2_a.cpu(), y_v2_b.cpu(), y_v2_c.cpu()

            def _st_comp(ye=ye, ya=ya, yb=yb, yc=yc):
                return dict(
                    rel=_rel(ya, ye),
                    row_max=_row_max(ya, ye),
                    nonfinite=float((~torch.isfinite(ya)).sum()),
                    det_ab=0.0 if torch.equal(ya, yb) else 1.0,
                    det_ac=0.0 if torch.equal(ya, yc) else 1.0,
                )

            if not check("composed_b05", lab[s]["set"], _st_comp,
                         lambda m: m["nonfinite"] == 0 and m["det_ab"] == 0 and m["det_ac"] == 0
                         and m["rel"] < COMPOSED_TOL and m["row_max"] < COMPOSED_ROW_TOL):
                bad.update({"composed_v2"})

    # ---- 5. TIMED REGIONS
    all_ranks = list(range(world))

    def should_run(name: str) -> bool:
        return name in want_regions and name not in bad

    s_one = sets[0]
    labs_all = [lab[s] for s in sets]
    labs_one = [dict(set="one", layer=s_one[0], routing=s_one[1])]

    # 5a. Prep & collectives
    if should_run("k1_v2"):
        B.run("k1_v2", fn_k1_v2, [(Xo[s_one], Wt[s_one[0]]["gt_d"])], labs_one)
    if should_run("k1_old"):
        B.run("k1_old", fn_k1_old, [(Xo[s_one], Wt[s_one[0]]["gt_d"])], labs_one)
    if should_run("ag_pkt"):
        pkt_own = fn_k1_v2(Xo[s_one], Wt[s_one[0]]["gt_d"])
        rt.wait(pkt_own)
        B.run("ag_pkt", fn_ag, [(pkt_own,)], labs_one, sync=do_sync)
    if should_run("ag_x"):
        B.run("ag_x", fn_ag, [(Xo[s_one],)], labs_one, sync=do_sync)
    if should_run("ag_rec"):
        rec_own = fn_k1_old(Xo[s_one], Wt[s_one[0]]["gt_d"])
        rt.wait(rec_own)
        B.run("ag_rec", fn_ag, [(rec_own,)], labs_one, sync=do_sync)
    if should_run("rs_buf"):
        buf_d = torch.zeros((T + (2 + NMB) * 128 + 1, H), dtype=torch.bfloat16, device=dev)
        B.run("rs_buf", fn_rs_buf, [(buf_d,)], labs_one, sync=do_sync)
    if should_run("rs_xt"):
        out_d = torch.zeros((T + 256, H), dtype=torch.bfloat16, device=dev)
        B.run("rs_xt", fn_rs_xt, [(out_d,)], labs_one, sync=do_sync)
    if should_run("k2_v2"):
        B.run("k2_v2", fn_k2_v2, [(Pktd[s], live_all_d, e0_d, sdim_d, wd_d) for s in sets], labs_all)
    if should_run("k2_old"):
        B.run("k2_old", fn_k2_old, [(Recd[s], e0_d, sd_old_d, wd_old_d) for s in sets], labs_all)

    # 5b. Standalone kernels (all 16 ranks for main kernels, prof_ranks for ablations)
    if should_run("es_dr"):
        B.run("es_dr", fn_es_dr,
              [(Xd[s], *Wt[s[0]]["r1"], *es_htab_d[s], sd_old_d) for s in sets],
              labs_all, prof_ranks=all_ranks)
    for v, wkey, xmap in (("v2_fp8", "v2", Pktd), ("v2_bf16", "v2", Xd), ("v2_fp8_r1", "r1", Pktd)):
        if should_run(v):
            B.run(v, fn_v2[v],
                  [(xmap[s], *Wt[s[0]][wkey], *v2_htab_d[s]) for s in sets],
                  labs_all, prof_ranks=all_ranks)
    for v in ABLATE_REGIONS:
        if should_run(v):
            B.run(v, fn_v2[v], [(Pktd[s], *Wt[s[0]][V2.WLAY[v]], *v2_htab_d[s]) for s in sets], labs_all)

    # 5c. Full composed 16-rank MoE layer (only router-driven sets `uniform` and `text`, since K1 computes live routes!)
    comp_sets = [s for s in sets if s[1] in ("uniform", "text")]
    comp_labs = [lab[s] for s in comp_sets]
    if comp_sets:
        if should_run("composed_es_dr"):
            B.run("composed_es_dr", fn_comp_es,
                  [(Xo[s], Wt[s[0]]["gt_d"], *Wt[s[0]]["r1"], e0_d, sd_old_d, wd_old_d) for s in comp_sets],
                  comp_labs, prof_ranks=all_ranks, sync=do_sync)
        if should_run("composed_v2"):
            B.run("composed_v2", fn_comp_v2,
                  [(Xo[s], Wt[s[0]]["gt_d"], live_all_d, *Wt[s[0]]["r1"], e0_d, sdim_d, wd_d) for s in comp_sets],
                  comp_labs, prof_ranks=all_ranks, sync=do_sync)
        if should_run("composed_v2_bf16"):
            B.run("composed_v2_bf16", fn_comp_v2_bf16,
                  [(Xo[s], Wt[s[0]]["gt_d"], live_all_d, *Wt[s[0]]["r1"], e0_d, sdim_d, wd_d) for s in comp_sets],
                  comp_labs, prof_ranks=all_ranks, sync=do_sync)

    beat("done")
    B.barrier()
    if failures and rank == 0:
        print(f"V2 BENCH FAILURES ({len(failures)}): {failures}", flush=True)
    if failures:
        raise SystemExit(1)


# ------------------------------------------------------------------------------------------- summary
def summarize(out_dir: Path) -> dict:
    p = out_dir / ROWS_FILE
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []
    st_rows = [r for r in rows if r.get("part") == "selftest" and r.get("name", "").startswith("selftest_")]
    S = dict(
        selftest_ok=all(r.get("ok") for r in st_rows) if st_rows else None,
        selftest_count=len(st_rows),
        failed_selftests=[dict(name=r["name"], key=r.get("key"), errors=r.get("errors"))
                          for r in st_rows if not r.get("ok")],
        errors=[dict(name=r.get("name"), set=r.get("set"), error=r.get("error"))
                for r in rows if r.get("error")],
        collectives_and_prep={},
        per_set={},
    )
    by_name = {}
    for r in rows:
        if r.get("part") == "time" and not r.get("error"):
            by_name.setdefault(r["name"], {})[r.get("set", "one")] = r

    for n in ONE_SET_REGIONS:
        r = by_name.get(n, {}).get("one")
        if r:
            S["collectives_and_prep"][n] = dict(max_us=r.get("max_us"), med_us=r.get("med_us"), us=r.get("us"))

    all_sets = sorted({st for d in by_name.values() for st in d if st != "one"})
    for st in all_sets:
        entry = {}
        for n in ("k2_old", "k2_v2", "es_dr", "v2_fp8", "v2_bf16", "v2_fp8_r1", "v2_dma", "v2_dma_w", "v2_pe",
                  "composed_es_dr", "composed_v2", "composed_v2_bf16"):
            r = by_name.get(n, {}).get(st)
            if r and r.get("max_us") is not None:
                entry[n] = dict(max_us=r["max_us"], med_us=r["med_us"])
        vk = "v2_fp8_r1" if "v2_fp8_r1" in entry else "v2_fp8"
        if "es_dr" in entry and vk in entry:
            entry["kernel_speedup"] = round(entry["es_dr"]["max_us"] / entry[vk]["max_us"], 3)
            entry["kernel_48L_es_ms"] = round(N_LAYERS * entry["es_dr"]["max_us"] / 1e3, 2)
            entry["kernel_48L_v2_ms"] = round(N_LAYERS * entry[vk]["max_us"] / 1e3, 2)
        if "composed_es_dr" in entry and "composed_v2" in entry:
            entry["composed_speedup"] = round(entry["composed_es_dr"]["max_us"] / entry["composed_v2"]["max_us"], 3)
            entry["composed_48L_es_ms"] = round(N_LAYERS * entry["composed_es_dr"]["max_us"] / 1e3, 2)
            entry["composed_48L_v2_ms"] = round(N_LAYERS * entry["composed_v2"]["max_us"] / 1e3, 2)
        cp = S["collectives_and_prep"]
        if all(k in cp for k in ("k1_v2", "ag_pkt", "rs_buf")) and "k2_v2" in entry and vk in entry:
            est_v2 = cp["k1_v2"]["max_us"] + cp["ag_pkt"]["max_us"] + entry["k2_v2"]["max_us"] \
                + entry[vk]["max_us"] + cp["rs_buf"]["max_us"]
            entry["est_composed_v2_us"] = round(est_v2, 2)
            entry["est_48L_v2_ms"] = round(N_LAYERS * est_v2 / 1e3, 2)
        if all(k in cp for k in ("k1_old", "ag_x", "ag_rec", "rs_xt")) and "k2_old" in entry and "es_dr" in entry:
            est_es = cp["k1_old"]["max_us"] + cp["ag_x"]["max_us"] + cp["ag_rec"]["max_us"] \
                + entry["k2_old"]["max_us"] + entry["es_dr"]["max_us"] + cp["rs_xt"]["max_us"]
            entry["est_composed_es_us"] = round(est_es, 2)
            entry["est_48L_es_ms"] = round(N_LAYERS * est_es / 1e3, 2)
        S["per_set"][st] = entry
    return S


def print_summary(S: dict) -> None:
    print(f"== Track 2C Prefill MoE V2 bench: selftest_ok={S['selftest_ok']} ({S['selftest_count']} checks)", flush=True)
    if S["collectives_and_prep"]:
        print("   prep & collectives (max_us / med_us):", flush=True)
        for k, v in S["collectives_and_prep"].items():
            print(f"     {k:12s}: max={v['max_us']} us, med={v['med_us']} us", flush=True)
    for st, d in S["per_set"].items():
        parts = []
        for k in ("es_dr", "v2_fp8", "v2_bf16", "v2_fp8_r1", "v2_dma", "v2_dma_w", "v2_pe",
                  "k2_old", "k2_v2", "composed_es_dr", "composed_v2", "composed_v2_bf16"):
            if k in d:
                parts.append(f"{k}={d[k]['max_us']}us")
        if "kernel_speedup" in d:
            parts.append(f"kern_x={d['kernel_speedup']} ({d['kernel_48L_es_ms']}->{d['kernel_48L_v2_ms']}ms/48L)")
        if "composed_speedup" in d:
            parts.append(f"comp_x={d['composed_speedup']} ({d['composed_48L_es_ms']}->{d['composed_48L_v2_ms']}ms/48L)")
        print(f"   {st:12s}: " + ", ".join(parts), flush=True)
    for e in S["failed_selftests"] + S["errors"]:
        print(f"   ERROR {e}", flush=True)
    print("V2_MOE_SUMMARY " + json.dumps(S, default=str)[:2000], flush=True)


# ------------------------------------------------------------------------------------------- CLI driver
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layers", default="1,15,40", help="comma list of layer indices (default: 1,15,40)")
    ap.add_argument("--routings", default="uniform,text,skew,hot,j148",
                    help="comma list of routing regimes (uniform,text,skew,hot,j148)")
    ap.add_argument("--model-dir", default=os.environ.get("QWEN_MODEL_DIR", "/model"))
    ap.add_argument("--synthetic", action="store_true", help="use deterministic synthetic FP8 weights & inputs")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--stall", type=float, default=1500.0)
    ap.add_argument("--deadline", type=float, default=7200.0)
    ap.add_argument("--prof-ranks", default="0,8")
    ap.add_argument("--regions", default="", help="comma list of regions to time (default: all)")
    ap.add_argument("--skip", default="", help="comma list: selftest")
    ap.add_argument("--summarize", default=None, help="summarize existing output directory and exit")
    a = ap.parse_args()

    if a.summarize:
        print_summary(summarize(Path(a.summarize)))
        return 0

    import torch

    out = common.out_dir()
    cores = common.job_cores(WORLD)
    print(json.dumps(dict(probe="track2c_v2_moe", cores=cores, chips=common.chip_layout(cores),
                          args=vars(a), env=common.env_meta())), flush=True)

    x_path = None
    if not a.synthetic:
        from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import text_proxy_rows
        x_path = Path(common.fresh_tmp("v2_x_")) / "x.pt"
        torch.save(text_proxy_rows(a.model_dir, T).contiguous(), x_path)

    hb = Path(common.fresh_tmp("hb_v2moe_"))
    pack = dict(
        hb=str(hb), out=str(out / ROWS_FILE), iters=a.iters, warm=a.warm, label="v2_moe_ep16",
        cores=cores, x_path=str(x_path) if x_path else None, model_dir=a.model_dir, synthetic=a.synthetic,
        layers=[int(v) for v in a.layers.split(",") if v],
        routings=[v.strip() for v in a.routings.split(",") if v.strip()],
        prof_ranks=[int(v) for v in a.prof_ranks.split(",") if v],
        regions=[v.strip() for v in a.regions.split(",") if v.strip()],
        skip=[v.strip() for v in a.skip.split(",") if v.strip()],
    )
    t0 = time.time()
    rc = common.spawn_watched(rank_main, cores, pack, hb, a.stall, "v2_moe_ep16", deadline_s=a.deadline)
    print(f"[v2_moe] rc={rc} after {time.time() - t0:.0f} s", flush=True)
    S = summarize(out)
    (out / SUMMARY_FILE).write_text(json.dumps(S, indent=1, default=str))
    print_summary(S)
    print(f"V2_MOE_EXIT {rc}", flush=True)
    return rc


if __name__ == "__main__":
    common.main_guard(main)
