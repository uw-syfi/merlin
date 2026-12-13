"""Plan 41 (Phase 0A of the disaggregated prefill/decode roadmap): in-graph collective costs of the 16-chip layout.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd.p0a --parts topo,coll,a2a,hc --ep 16
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd.p0a --summarize <dir with p0a_rows.jsonl>

Every measurement is an in-graph XLA collective as the engine issues it (torch functional collectives traced into a
compiled region, one process per LNC2 logical core, a gloo world), timed by the NRT system profile only (no device
profile: no NTFF, no DGE notifications). A point compiles one region per chain length K; every execution is preceded
by a CPU (gloo) barrier so the ranks launch together; rank 0's device time per execution is the union of its
`nc_exec_running` spans; per K the median over `iters` calls, per point the median over `repeats` repeats.

Parts (rows -> $VIBESYS_ARTIFACTS_DIR/p0a_rows.jsonl, summary -> p0a_summary.json):

topo  which logical cores share a chip: `neuron-ls -j` (neuroncore_ids and connected_to per device) and sysfs
      (/sys/devices/virtual/neuron_device/neuron*/core_count, info/connected_devices); the job's cores mapped to their
      devices and the links between the job's chips. Inside the coll part, `neuron-ls -j` again while the ranks hold
      their cores (processes per device: the runtime's own view of where each rank landed).
coll  (1) TP4 = the job's first 4 cores (one chip) and TP8 = its first 8 (two chips): all-reduce [N, 2560] bf16,
      all-gather of the [N, 2560 / tp] shards (output reassembly), all-gather of [N, 2560] + fixed-order sum (the AR
      replacement of plan 30, decode only), at N = 24 (decode, B_grp 8 x L 3) and N = 2048 (prefill chunk); chains of
      K = 0 / 1 / 16 / 96 collectives per region (x = coll(x) * c), plus the same chain of multiplies alone (control).
      per-call latency = t1 - t0, chained slope = (t96 - t16) / 80, decode step = t96 - t0 (96 collectives per step).
a2a   (3) token-deduplicated MoE all-to-all over the job's first --ep cores (engine/program.py a2a_dispatch /
      a2a_combine; probe_pd/a2a.py): decode T = 192 tokens (B_tot 64 x L 3), prefill T = 8192, top-10 of 512 experts,
      real (j148) and uniform routing. Bitwise check of every token's combined row first; then chains of the
      all_to_all of the row buffer, of the routing buffer, of whole layers (dispatch -> stand-in experts -> combine),
      of the layer without collectives, and the all-gather dispatch / reduce-scatter combine baselines.
hc    (2) TP4-sharded HC combine+mix on the job's first chip (probe_pd/hc_parts*.py): self-test against the replicated
      torch reference and today's replicated hc_nki kernel at N = 24 and 2048 (exit non-zero on a mismatch, and no
      timing), then chains of K = 1 / 17 ops: replicated control, sharded with all-reduce of pre, sharded with
      all-gather of pre (PE/DVE sum), kernels alone (no collectives; attribution only).

Safeguards: neuronx-cc runs with its cwd in a fresh temp directory (every rank); a heartbeat watchdog kills a rank
group that makes no progress for --stall seconds and prints each rank's last step; NEURON_RT_ROOT_COMM_ID is set per
group to a free local port; HBM use is small (the largest buffers are 42 MB).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common

H = 2560
ROWS_DEC, ROWS_PRE = 24, 2048
KS_COLL = (0, 1, 16, 96)
KS_HC = (1, 17)
KS_A2A = (0, 1, 16)
KS_A2A_STEP = (0, 1, 16, 48)  # decode layer chain at the no-drop capacity: 48 layers = one decode step
KS_A2A_PRE = (0, 1, 8)
LAYERS = 48
HC_OPS_PER_STEP = 192  # the brief's count; today's engine runs 96 combine+mix per decode forward (2 per layer)
T_DEC, T_PRE = 192, 8192
NEURON_LS = "/opt/aws/neuron/bin/neuron-ls"
ROWS_FILE = "p0a_rows.jsonl"
TARGETS = dict(tp4_decode_step_ms=2.0, hc_tp4_step_ms=2.5, ep32_decode_step_ms=5.0, ep16_prefill_step_ms=55.0,
               pivot_ep32_decode_ms=9.0)


# ------------------------------------------------------------------------------------------- topology
def _read(p: Path):
    try:
        return p.read_text().strip()
    except OSError:
        return None


def neuron_ls() -> list | None:
    try:
        r = subprocess.run([NEURON_LS, "-j"], capture_output=True, text=True, timeout=120)
        return json.loads(r.stdout)
    except Exception as e:  # noqa: BLE001
        print(f"neuron-ls failed: {type(e).__name__}: {e}", flush=True)
        return None


def topology(cores: list[int]) -> dict:
    nls = neuron_ls()
    devs = {}
    for d in nls or []:
        devs[int(d["neuron_device"])] = dict(
            cores=d.get("neuroncore_ids"), connected_to=d.get("connected_to"), nc_count=d.get("nc_count"),
            lnc=d.get("logical_neuroncore_config"), bdf=d.get("bdf"), numa=d.get("numa_node"),
            procs=len(d.get("neuron_processes") or []))
    sysfs = {}
    root = Path("/sys/devices/virtual/neuron_device")
    for p in sorted(root.glob("neuron*"), key=lambda q: int(q.name[6:]) if q.name[6:].isdigit() else 1 << 30):
        sysfs[p.name] = dict(physical_cores=_read(p / "core_count"), connected=_read(p / "info" / "connected_devices"))
    core_dev = {int(c): dv for dv, v in devs.items() for c in (v["cores"] or [])}
    job_devs = sorted({core_dev[c] for c in cores if c in core_dev})
    links = sorted({(a, b) for a in job_devs for b in (devs[a]["connected_to"] or []) if b in job_devs and a < b})
    by_dev = {dv: [c for c in cores if core_dev.get(c) == dv] for dv in job_devs}
    rule = all(core_dev.get(c) == c // common.CORES_PER_CHIP for c in cores) if core_dev else None
    return dict(job_cores=cores, job_devices=job_devs, cores_by_device=by_dev, links_among_job_devices=links,
                core_to_device_is_core_div_4=rule, devices=devs, sysfs=sysfs, neuron_ls_ok=nls is not None,
                visible_cores_env=os.environ.get("NEURON_RT_VISIBLE_CORES"))


# ------------------------------------------------------------------------------------------- rank-side bench
class Bench:
    """Per-rank timing harness: every point compiles one region per K, runs it once per K (compile + load), agrees
    across ranks that every K ran, warms, then times every K under rank 0's NRT system profile."""

    def __init__(self, rank, world, beat, out_path, iters, repeats, warm, group_label, cores):
        import torch
        import torch.distributed as dist

        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

        self.torch, self.dist, self.rt = torch, dist, rt
        self.rank, self.world, self.beat, self.out = rank, world, beat, Path(out_path)
        self.iters, self.repeats, self.warm = iters, repeats, warm
        self.label, self.cores = group_label, cores

    def barrier(self):  # dist.barrier() trips on the PrivateUse1 hooks; a CPU all_reduce is a barrier on gloo
        self.dist.all_reduce(self.torch.zeros(1))

    def agree(self, ok: bool) -> bool:
        t = self.torch.tensor([0.0 if ok else 1.0])
        self.dist.all_reduce(t)
        return float(t.item()) == 0.0

    def row(self, **kw):
        if self.rank == 0:
            r = dict(group=self.label, world=self.world, cores=self.cores, chips=len(common.chip_layout(self.cores)),
                     time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **kw)
            with open(self.out, "a") as f:
                f.write(json.dumps(r, default=str) + "\n")
            print("ROW " + json.dumps({k: v for k, v in r.items() if k not in ("cores", "reps")}, default=str)[:1500],
                  flush=True)

    def run(self, name: str, fns: dict, args: tuple, **meta):
        rt, torch = self.rt, self.torch
        ks = sorted(fns)
        ok, err = True, None
        t0 = time.time()
        for k in ks:
            self.beat(f"{self.label} {name} K={k} compile+first run")
            self.barrier()
            if ok:
                try:
                    rt.wait(fns[k](*args))
                except Exception as e:  # noqa: BLE001 - recorded in the row
                    ok, err = False, f"K={k}: {type(e).__name__}: {str(e)[:800]}"
            self.barrier()
        if not self.agree(ok):
            self.row(name=name, error=err or "another rank failed", **meta)
            return None
        compile_s = time.time() - t0
        self.beat(f"{self.label} {name} warm")
        for k in ks:
            for _ in range(self.warm):
                self.barrier()
                rt.wait(fns[k](*args))
        self.barrier()
        prof, rtm = None, None
        if self.rank == 0:
            prof = Path(common.fresh_tmp("p0a_prof_"))
            rtm = torch.classes.neuron.Runtime()
            rtm.start_profiling(str(prof), ["system_profile"], [0], None, None)
        self.beat(f"{self.label} {name} timed")
        try:
            for _ in range(self.repeats):
                for k in ks:
                    for _ in range(self.iters):
                        self.barrier()
                        rt.wait(fns[k](*args))
        finally:
            if self.rank == 0:
                rtm.stop_profiling()
        out = None
        if self.rank == 0:
            try:
                from merlin.serving.qwen3_8_flash_next.neuron.sim_l1.collectives import _export

                spans = _export(prof)
                execs = sorted(e for v in spans.values() for e in v)
                n = self.repeats * len(ks) * self.iters
                if len(execs) != n:
                    raise RuntimeError(f"expected {n} executions in the profile, got {len(execs)}")
                reps = {str(k): [] for k in ks}
                for r in range(self.repeats):
                    for i, k in enumerate(ks):
                        lo = (r * len(ks) + i) * self.iters
                        reps[str(k)].append(statistics.median(ms for _, ms in execs[lo:lo + self.iters]))
                t = {k: statistics.median(v) for k, v in reps.items()}
                out = dict(name=name, t_ms=t, reps=reps, compile_s=round(compile_s, 1), iters=self.iters,
                           repeats=self.repeats, **meta)
                self.row(**out)
            except Exception as e:  # noqa: BLE001
                self.row(name=name, error=f"profile: {type(e).__name__}: {str(e)[:800]}", **meta)
            finally:
                shutil.rmtree(prof, ignore_errors=True)
        self.barrier()
        return out


def _chain(step, k: int, tail=None):
    """f(x) = step applied k times (k = 0: tail(x), the region's fixed cost with the same final op)."""
    def f(x):
        if k == 0:
            return tail(x) if tail is not None else x * 0.5
        for _ in range(k):
            x = step(x)
        return x

    return f


def _setup_rank(rank: int, prefix: str):
    os.chdir(common.fresh_tmp(f"{prefix}_r{rank}_"))
    import torch
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    return torch, dist, rt, dist.group.WORLD, rt.device(0)


# ------------------------------------------------------------------------------------------- (1) coll
def coll_rank(rank: int, world: int, pack: dict) -> None:
    beat = common.Beat(pack["hb"], rank)
    torch, dist, rt, group, dev = _setup_rank(rank, "p0a_coll")
    import torch.distributed._functional_collectives as fc

    B = Bench(rank, world, beat, pack["out"], pack["iters"], pack["repeats"], pack["warm"], pack["label"],
              pack["cores"])
    bf = torch.bfloat16
    # self-check: the all-reduce of rank+1 equals world (world + 1) / 2 exactly
    chk = rt.compile(lambda t: fc.all_reduce(t, "sum", group))
    got = chk(torch.full((128, 128), float(rank + 1), dtype=torch.float32).to(dev)).cpu()
    ok = B.agree(bool(torch.all(got == world * (world + 1) / 2)))
    beat(f"{pack['label']} all-reduce self-check {'ok' if ok else 'FAILED'}")
    if not ok:
        raise RuntimeError("all-reduce self-check failed")
    # where the ranks landed, in the runtime's own view: processes per device while every rank holds its core
    pids = [None] * world
    dist.all_gather_object(pids, os.getpid())
    if rank == 0:
        nls = neuron_ls()
        B.row(name="topology_runtime", rank_pids=pids, expected_device_by_rank=[c // 4 for c in pack["cores"]],
              procs_by_device={int(d["neuron_device"]): [p.get("pid") for p in d.get("neuron_processes") or []]
                               for d in (nls or [])})
    B.barrier()

    inv = 1.0 / world
    for label, rows in (("dec", ROWS_DEC), ("pre", ROWS_PRE)):
        x = torch.full((rows, H), float(rank + 1), dtype=bf).to(dev)
        xs = torch.full((rows, H // world), float(rank + 1), dtype=bf).to(dev)
        msg = rows * H * 2
        pts = [
            ("mul", x, lambda v: v * inv, dict(op="mul_control", bytes_in=msg, bytes_out=msg)),
            ("all_reduce", x, lambda v: fc.all_reduce(v, "sum", group) * inv,
             dict(op="all_reduce", bytes_in=msg, bytes_out=msg)),
            ("all_gather", xs, lambda v: fc.all_gather_tensor(v, 0, group)[:rows] * 0.5,
             dict(op="all_gather_shard", bytes_in=msg // world, bytes_out=msg)),
        ]
        if label == "dec":
            pts.append(("all_gather_sum", x,
                        lambda v: (fc.all_gather_tensor(v, 0, group).view(world, rows, H).float().sum(0) * inv).to(bf),
                        dict(op="all_gather_sum", bytes_in=msg, bytes_out=msg * world)))
        for name, inp, step, meta in pts:
            fns = {k: rt.compile(_chain(step, k)) for k in KS_COLL}
            B.run(f"{name}_{label}", fns, (inp,), rows=rows, size=label, part="coll", **meta)
            del fns
            gc.collect()


# ------------------------------------------------------------------------------------------- (3) a2a
def a2a_rank(rank: int, world: int, pack: dict) -> None:
    beat = common.Beat(pack["hb"], rank)
    torch, dist, rt, group, dev = _setup_rank(rank, "p0a_a2a")
    import torch.distributed._functional_collectives as fc

    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import a2a as A

    B = Bench(rank, world, beat, pack["out"], pack["iters"], pack["repeats"], pack["warm"], pack["label"],
              pack["cores"])
    bf = torch.bfloat16
    k = A.K

    def a2a_fn(v):
        return fc.all_to_all_single(v, None, None, group)

    rows_real = A.real_rows()
    rank_f = torch.tensor([float(rank)], dtype=torch.float32).to(dev)
    mismatches_total = 0
    for phase, T in (("dec", T_DEC), ("pre", T_PRE)):
        if phase not in pack["phases"]:
            continue
        S = T // world
        n_lay = max(KS_A2A_STEP) if phase == "dec" else max(KS_A2A_PRE)
        routes = {kind: A.draw_routes(kind, T, n_lay, seed=41 + (kind == "uniform"), rows=rows_real)
                  for kind in ("real", "uniform")}
        stats_tid = {kind: A.draw_routes(kind, T, LAYERS * (4 if phase == "dec" else 1), seed=4100 + i, rows=rows_real)
                     for i, kind in enumerate(("real", "uniform"))}
        stats = {kind: A.cap_stats(t, world) for kind, t in stats_tid.items()}
        caps = [S]  # no-drop capacity: a token reaches a rank at most once
        if phase == "dec":
            caps.append(max(1, S // 2))  # timing-only what-if (drops tokens): a second buffer size for the fit
        else:
            caps.append(int(stats["uniform"]["max_pair"]))  # the uniform-routing no-drop cap seen over 48 layers
        caps = sorted(set(caps), reverse=True)
        B.row(name=f"a2a_cap_stats_{phase}", part="a2a", phase=phase, T=T, S=S, caps=caps, stats=stats,
              engine_cf2_cap=A.engine_capacity(S, world, 2.0), routes_src_sha256=A.ROUTES_SRC_SHA256)
        del stats_tid
        x_all = A.payload(T, H)
        x = x_all[rank * S:(rank + 1) * S].contiguous().to(dev)
        tids = {kd: r[:, rank * S:(rank + 1) * S].contiguous() for kd, r in routes.items()}
        tws = {kd: A.gate_weights(t, seed=7) for kd, t in tids.items()}
        dtid = {kd: t.to(dev) for kd, t in tids.items()}
        dtw = {kd: t.to(dev) for kd, t in tws.items()}

        # ---- bitwise check of every token's combined row (layer 0 of each routing, every capacity)
        for cap in caps:
            fn1 = rt.compile(lambda xx, ti, tw, rf, cap=cap: A.layer(xx, ti, tw, rf, world, cap, a2a_fn))
            for kind in ("real", "uniform"):
                beat(f"{pack['label']} a2a validate {phase} cap={cap} {kind}")
                B.barrier()
                err = None
                try:
                    out = fn1(x, dtid[kind][0], dtw[kind][0], rank_f).cpu()
                except Exception as e:  # noqa: BLE001
                    out, err = None, f"{type(e).__name__}: {str(e)[:800]}"
                B.barrier()
                if not B.agree(err is None):
                    B.row(name=f"a2a_validate_{phase}", part="a2a", phase=phase, cap=cap, routing=kind,
                          error=err or "another rank failed")
                    continue
                ref, kept = A.reference_layer(x_all, routes[kind][0], world, cap)
                ref_mine, kept_mine = ref[rank * S:(rank + 1) * S], kept[rank * S:(rank + 1) * S]
                bad_rows = int((out != ref_mine).any(-1).sum())
                bad_ck = int((out.double().sum(-1) != ref_mine.double().sum(-1)).sum())
                c = torch.tensor([bad_rows, bad_ck, int((kept_mine < k).sum()), S], dtype=torch.float64)
                dist.all_reduce(c)
                mismatches_total += int(c[0]) + int(c[1])
                B.row(name=f"a2a_validate_{phase}", part="a2a", phase=phase, T=T, S=S, cap=cap, routing=kind,
                      bitwise_bad_rows=int(c[0]), checksum_bad_tokens=int(c[1]), tokens_with_drops=int(c[2]),
                      tokens=int(c[3]), ok=int(c[0]) == 0 and int(c[1]) == 0)
            del fn1
            gc.collect()

        # ---- timing (routing content does not change shapes or cost; the real draw is used)
        ks_layer = KS_A2A_STEP if phase == "dec" else KS_A2A_PRE
        for cap in caps:
            n = world * cap
            meta = dict(part="a2a", phase=phase, T=T, S=S, cap=cap, no_drop=cap == S)
            xb = torch.full((n, H), float(rank + 1), dtype=bf).to(dev)
            pts = [
                ("a2a_rows", xb, lambda v: a2a_fn(v) * 0.5, KS_A2A, dict(op="all_to_all", bytes_in=n * H * 2)),
                ("mul_rows", xb, lambda v: v * 0.5, KS_A2A, dict(op="mul_control", bytes_in=n * H * 2)),
            ]
            if cap == S:
                rb = torch.full((n, 2 * k), float(rank + 1), dtype=torch.float32).to(dev)
                pts.append(("a2a_routing", rb, lambda v: a2a_fn(v) * 0.5, KS_A2A,
                            dict(op="all_to_all", bytes_in=n * 2 * k * 4)))
            for name, inp, step, ks, m in pts:
                fns = {kk: rt.compile(_chain(step, kk)) for kk in ks}
                B.run(f"{name}_{phase}", fns, (inp,), **meta, **m)
                del fns
                gc.collect()
            for name, coll in (("layer", a2a_fn), ("layer_noa2a", lambda v: v)):
                if name == "layer_noa2a" and cap != S:
                    continue
                ks = ks_layer if (name == "layer" and cap == S) else (KS_A2A if phase == "dec" else KS_A2A_PRE)

                def make(kk, coll=coll, cap=cap):
                    def f(xx, ti, tw, rf):
                        if kk == 0:
                            return (xx.float() * 0.5 + ti[0, :, :1].float() + tw[0, :, :1]).to(bf)
                        for j in range(kk):
                            o = A.layer(xx, ti[j], tw[j], rf, world, cap, coll)
                            xx = (o * 0.1).to(bf)
                        return xx

                    return f

                fns = {kk: rt.compile(make(kk)) for kk in ks}
                B.run(f"{name}_{phase}", fns, (x, dtid["real"], dtw["real"], rank_f), op=name, **meta)
                del fns
                gc.collect()

        # ---- all-gather dispatch / reduce-scatter combine baselines (no dedup: every rank gets all T rows)
        xg = torch.full((S, H), float(rank + 1), dtype=bf).to(dev)
        xr = torch.full((T, H), float(rank + 1), dtype=bf).to(dev)
        for name, inp, step, m in (
                ("ag_dispatch", xg, lambda v: fc.all_gather_tensor(v, 0, group)[:S] * 0.5,
                 dict(op="all_gather", bytes_in=S * H * 2, bytes_out=T * H * 2)),
                ("rs_combine", xr, lambda v: fc.reduce_scatter_tensor(v, "sum", 0, group).repeat(world, 1) * 0.5,
                 dict(op="reduce_scatter", bytes_in=T * H * 2, bytes_out=S * H * 2))):
            fns = {kk: rt.compile(_chain(step, kk)) for kk in KS_A2A}
            B.run(f"{name}_{phase}", fns, (inp,), part="a2a", phase=phase, T=T, S=S, **m)
            del fns
            gc.collect()
    B.row(name="a2a_validate_total", part="a2a", mismatches=mismatches_total)
    if mismatches_total:
        raise RuntimeError(f"a2a bitwise check failed: {mismatches_total} bad rows / checksums")


# ------------------------------------------------------------------------------------------- (2) hc
def gather_bytes(dist, t, world: int) -> list:
    """Every rank's copy of t as raw bytes (uint8 view) over the gloo CPU group. j166: gloo rejects int16 ("Invalid
    scalar type"), so bf16 can't travel as its int16 bits; a byte view works for every dtype and compares bitwise."""
    import torch

    v = t.contiguous().view(torch.uint8)
    out = [v.new_empty(v.shape) for _ in range(world)]
    dist.all_gather(out, v)
    return out


def hc_rank(rank: int, world: int, pack: dict) -> None:
    beat = common.Beat(pack["hb"], rank)
    torch, dist, rt, group, dev = _setup_rank(rank, "p0a_hc")
    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import hc_parts as P
    from merlin.serving.qwen3_8_flash_next.neuron.ops import hyperconnection as hcn
    from merlin.serving.qwen3_8_flash_next.neuron.ops.head import lnc

    B = Bench(rank, world, beat, pack["out"], pack["iters"], pack["repeats"], pack["warm"], pack["label"],
              pack["cores"])
    bf = torch.bfloat16
    parts = world
    part = torch.tensor([[rank]], dtype=torch.int32).to(dev)
    rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))  # noqa: E731

    # ---- self-test at the largest shapes the run uses: every rank, replicated reference first
    failures = []
    w = P.module_weights(4241)
    wfull = hcn.to_device(hcn.prep_nki(w, lnc()), dev)
    wtorch = hcn.to_device(w, dev)
    wp = hcn.to_device(P.prep_part(w, rank, parts), dev)
    B.row(name="hc_weight_bytes", part="hc", per_core_sharded=P.weight_bytes({k: v for k, v in wp.items()}),
          per_core_replicated=sum(wfull[k].numel() * wfull[k].element_size() for k in ("nki_wd", "nki_up", "nki_w1")))
    for n in (ROWS_DEC, ROWS_PRE):
        g = torch.Generator().manual_seed(77 + n)
        s = (torch.randn(n, 4 * H, generator=g) * 0.5).to(bf)
        y = (torch.randn(n, H, generator=g) * 0.5).to(bf)
        ij = torch.randn(n, 4, generator=g).to(bf)
        ds, dy, dij = s.to(dev), y.to(dev), ij.to(dev)
        beat(f"hc self-test N={n} references")
        f_t = rt.compile(lambda a, b, c: P.combine_mix_torch(a, b, c, wtorch))
        f_n = rt.compile(lambda a, b, c: P.rep_combine_mix(a, b, c, wfull))
        ref_t = [t.cpu() for t in f_t(ds, dy, dij)]
        ref_n = [t.cpu() for t in f_n(ds, dy, dij)]
        res = {"rep_nki_vs_torch": [rel(a, b) for a, b in zip(ref_n, ref_t)]}
        ok = True
        for mode in ("ar", "ag"):
            beat(f"hc self-test N={n} mode={mode}")
            B.barrier()
            err = None
            try:
                f_s = rt.compile(lambda a, b, c, mode=mode: P.tp_combine_mix(a, b, c, part, wp, mode, group))
                sh = [t.cpu() for t in f_s(ds, dy, dij)]
            except Exception as e:  # noqa: BLE001
                sh, err = None, f"{type(e).__name__}: {str(e)[:800]}"
            B.barrier()
            if not B.agree(err is None):
                failures.append(f"N={n} {mode}: {err or 'another rank failed'}")
                ok = False
                continue
            e_new, e_mix, e_inj = (rel(a, b) for a, b in zip(sh, ref_t))
            equal_ranks = all(all(torch.equal(b, sh[i].contiguous().view(torch.uint8))
                                  for b in gather_bytes(dist, sh[i], world)) for i in range(3))
            new_bitwise_rep = bool(torch.equal(sh[0], ref_n[0]))
            good = (e_mix < P.SELF_TEST_TOL and e_inj < P.SELF_TEST_TOL and e_new < 1e-3 and equal_ranks
                    and all(bool(torch.isfinite(t.float()).all()) for t in sh))
            good = B.agree(good)
            res[mode] = dict(rel_new=e_new, rel_mixed=e_mix, rel_inj=e_inj, rel_mixed_vs_rep_nki=rel(sh[1], ref_n[1]),
                             ranks_bitwise_equal=equal_ranks, new_bitwise_equal_rep_nki=new_bitwise_rep, ok=good)
            if not good:
                ok = False
                failures.append(f"N={n} {mode}: {res[mode]}")
                if rank == 0:
                    print(f"HC SELF-TEST MISMATCH N={n} mode={mode}: {res[mode]}\n"
                          f"  sharded mixed[0,:8]={sh[1][0, :8].tolist()}\n"
                          f"  torch   mixed[0,:8]={ref_t[1][0, :8].tolist()}\n"
                          f"  sharded inj[0]={sh[2][0].tolist()} torch inj[0]={ref_t[2][0].tolist()}", flush=True)
        B.row(name="hc_selftest", part="hc", rows=n, ok=ok, tol=P.SELF_TEST_TOL, **res)
    if failures:
        B.row(name="hc_selftest_failed", part="hc", failures=failures)
        raise RuntimeError(f"TP4-sharded HC self-test failed: {failures}")

    # ---- timing: chains of K ops (new -> streams, mixed -> block output, inj -> inj), two modules alternating
    ws = [P.module_weights(5000 + i) for i in range(2)]
    wfulls = [hcn.to_device(hcn.prep_nki(wi, lnc()), dev) for wi in ws]
    wps = [hcn.to_device(P.prep_part(wi, rank, parts), dev) for wi in ws]
    for n in (ROWS_DEC, ROWS_PRE):
        g = torch.Generator().manual_seed(99 + n)
        args = ((torch.randn(n, 4 * H, generator=g) * 0.5).to(bf).to(dev),
                (torch.randn(n, H, generator=g) * 0.5).to(bf).to(dev), torch.randn(n, 4, generator=g).to(bf).to(dev))
        for var in ("rep", "ar", "ag", "nc"):
            def make(kk, var=var):
                def f(s, y, i):
                    for j in range(kk):
                        if var == "rep":
                            s, y, i = P.rep_combine_mix(s, y, i, wfulls[j % 2])
                        else:
                            s, y, i = P.tp_combine_mix(s, y, i, part, wps[j % 2], var, group)
                    return s, y, i

                return f

            fns = {kk: rt.compile(make(kk)) for kk in KS_HC}
            B.run(f"hc_{var}_{'dec' if n == ROWS_DEC else 'pre'}", fns, args, part="hc", rows=n, mode=var,
                  op=f"hc_combine_mix_{var}")
            del fns
            gc.collect()


# ------------------------------------------------------------------------------------------- summary
def _t(r, k):
    return r["t_ms"][str(k)]


def _slope(r, a, b):
    return (_t(r, b) - _t(r, a)) / (b - a)


def summarize(out_dir: Path) -> dict:
    rows = []
    for f in sorted(out_dir.glob(ROWS_FILE)):
        rows += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    ok_rows = [r for r in rows if "t_ms" in r]
    errors = [r for r in rows if "error" in r]
    S = dict(targets=TARGETS, errors=[{k: r.get(k) for k in ("group", "name", "error")} for r in errors])

    # (1) collectives
    coll = {}
    for r in ok_rows:
        if r.get("part") != "coll":
            continue
        d = dict(group=r["group"], world=r["world"], chips=r["chips"], op=r["op"], rows=r["rows"],
                 bytes_in=r["bytes_in"], bytes_out=r["bytes_out"], t0=_t(r, 0), t1=_t(r, 1),
                 per_call_ms=_t(r, 1) - _t(r, 0), slope16_ms=_slope(r, 1, 16), slope96_ms=_slope(r, 16, 96),
                 step96_ms=_t(r, 96) - _t(r, 0), region96_ms=_t(r, 96))
        coll[f"{r['group']}:{r['name']}"] = d
    for key, d in list(coll.items()):  # net of the chain's elementwise op (the mul control of the same size)
        mul = coll.get(f"{d['group']}:mul_{'dec' if d['rows'] == ROWS_DEC else 'pre'}")
        if mul and d["op"] != "mul_control":
            d["slope96_net_ms"] = d["slope96_ms"] - mul["slope96_ms"]
            d["step96_net_ms"] = d["step96_ms"] - (mul["step96_ms"] if d["op"] != "all_gather_shard" else 0.0)
    S["coll"] = coll
    tp4_ar = [d for d in coll.values() if d["world"] == 4 and d["op"] == "all_reduce" and d["rows"] == ROWS_DEC]
    if tp4_ar:
        v = tp4_ar[0]["step96_ms"]
        S["verdict_tp4_decode"] = dict(step96_ms=v, target=TARGETS["tp4_decode_step_ms"],
                                       pass_=v <= TARGETS["tp4_decode_step_ms"])

    # (2) HC
    hc = {}
    for r in ok_rows:
        if r.get("part") != "hc":
            continue
        per_op = _slope(r, 1, 17)
        hc[r["name"]] = dict(mode=r["mode"], rows=r["rows"], t1_ms=_t(r, 1), per_op_us=per_op * 1e3,
                             step192_ms=per_op * HC_OPS_PER_STEP, step96_ms=per_op * 96)
    S["hc"] = hc
    S["hc_selftest"] = [r for r in rows if r.get("name", "").startswith("hc_selftest")]
    best = [v for k, v in hc.items() if v["rows"] == ROWS_DEC and v["mode"] in ("ar", "ag")]
    if best:
        b = min(best, key=lambda v: v["per_op_us"])
        S["verdict_hc_tp4"] = dict(best_mode=b["mode"], per_op_us=b["per_op_us"], step192_ms=b["step192_ms"],
                                   step96_ms=b["step96_ms"], target=TARGETS["hc_tp4_step_ms"],
                                   pass_192=b["step192_ms"] <= TARGETS["hc_tp4_step_ms"],
                                   pass_96=b["step96_ms"] <= TARGETS["hc_tp4_step_ms"])

    # (3) a2a
    a2a = {}
    for r in ok_rows:
        if r.get("part") != "a2a":
            continue
        d = dict(group=r["group"], world=r["world"], chips=r["chips"], phase=r["phase"], T=r["T"], S=r["S"],
                 cap=r.get("cap"), op=r.get("op"), bytes_in=r.get("bytes_in"), t0=_t(r, 0),
                 per_call_ms=_t(r, 1) - _t(r, 0))
        ks = sorted(int(k) for k in r["t_ms"])
        d["slope_ms"] = _slope(r, ks[1], ks[-1])
        if 48 in ks:
            d["step48_ms"] = _t(r, 48) - _t(r, 0)
        a2a[f"{r['group']}:{r['name']}:cap{r.get('cap')}"] = d
    S["a2a"] = a2a
    S["a2a_validate"] = [r for r in rows if r.get("name", "").startswith("a2a_validate")]
    S["a2a_cap_stats"] = [r for r in rows if r.get("name", "").startswith("a2a_cap_stats")]
    steps = {}
    for key, d in a2a.items():
        if d["op"] != "all_to_all" or not key.split(":")[1].startswith("a2a_rows"):
            continue
        g, ph, cap = d["group"], d["phase"], d["cap"]
        mul = a2a.get(f"{g}:mul_rows_{ph}:cap{cap}")
        rr = a2a.get(f"{g}:a2a_routing_{ph}:cap{d['S']}")
        lay = a2a.get(f"{g}:layer_{ph}:cap{cap}")
        noc = a2a.get(f"{g}:layer_noa2a_{ph}:cap{d['S']}")
        rows_net = d["slope_ms"] - (mul["slope_ms"] if mul else 0.0)
        rr_net = (rr["slope_ms"] - 0.0) if rr else 0.0
        e = dict(world=d["world"], phase=ph, T=d["T"], cap=cap, no_drop=cap == d["S"], a2a_rows_ms=rows_net,
                 a2a_routing_ms=rr_net, dispatch_ms=rows_net + rr_net, combine_ms=rows_net,
                 coll_step48_ms=LAYERS * (2 * rows_net + rr_net))
        if lay:
            e["layer_ms"] = lay["slope_ms"]
            e["layer_step48_ms"] = lay.get("step48_ms", LAYERS * lay["slope_ms"])
        if noc and cap == d["S"]:
            e["layer_noa2a_ms"] = noc["slope_ms"]
        steps[f"w{d['world']}:{ph}:cap{cap}"] = e
    S["a2a_steps"] = steps
    for w, ph, tgt, nm in ((32, "dec", TARGETS["ep32_decode_step_ms"], "verdict_ep32_decode"),
                           (16, "pre", TARGETS["ep16_prefill_step_ms"], "verdict_ep16_prefill"),
                           (16, "dec", None, "ep16_decode")):
        cand = [e for e in steps.values() if e["world"] == w and e["phase"] == ph and e["no_drop"]]
        if cand:
            e = cand[0]
            v = dict(coll_step48_ms=e["coll_step48_ms"], layer_step48_ms=e.get("layer_step48_ms"), target=tgt)
            if tgt is not None:
                v["pass_"] = e["coll_step48_ms"] <= tgt
            if nm == "verdict_ep32_decode":
                v["pivot_to_3x4c_ep16"] = e["coll_step48_ms"] > TARGETS["pivot_ep32_decode_ms"]
            S[nm] = v

    # sim model: t = a + bytes / bw per (op, world) over the measured sizes (net of the elementwise control)
    model = {}
    pts = {}
    for d in coll.values():
        if d["op"] in ("all_reduce", "all_gather_shard"):
            pts.setdefault((d["op"], d["world"], d["chips"]), []).append(
                (d["bytes_out"] if d["op"] == "all_gather_shard" else d["bytes_in"],
                 d.get("slope96_net_ms", d["slope96_ms"])))
    for key, e in steps.items():
        pts.setdefault(("all_to_all", e["world"], None), []).append((e["cap"] * e["world"] * H * 2, e["a2a_rows_ms"]))
    for (op, w, ch), p in pts.items():
        p = sorted(set(p))
        if len(p) >= 2:
            (b0, t0), (b1, t1) = p[0], p[-1]
            slope = (t1 - t0) / (b1 - b0) if b1 != b0 else float("nan")
            a = t0 - slope * b0
            model[f"{op}:w{w}"] = dict(points_bytes_ms=p, alpha_us=a * 1e3,
                                       bw_GBps=(1e-6 / slope) if slope > 0 else None,
                                       bytes_meaning="output bytes per rank" if op == "all_gather_shard" else
                                       "input bytes per rank")
        else:
            model[f"{op}:w{w}"] = dict(points_bytes_ms=p)
    S["sim_model"] = model
    return S


def print_summary(S: dict) -> None:
    print("=" * 100, flush=True)
    print("P0A SUMMARY (device ms from the NRT system profile; see p0a_summary.json)", flush=True)
    for k, d in S.get("coll", {}).items():
        print(f"  coll {k:32s} per_call {d['per_call_ms'] * 1e3:8.1f} us  slope16 {d['slope16_ms'] * 1e3:8.1f} us  "
              f"slope96 {d['slope96_ms'] * 1e3:8.1f} us  net {d.get('slope96_net_ms', float('nan')) * 1e3:8.1f} us  "
              f"step96 {d['step96_ms']:7.3f} ms", flush=True)
    for k, d in S.get("hc", {}).items():
        print(f"  hc   {k:16s} per op {d['per_op_us']:8.1f} us  x192 {d['step192_ms']:7.3f} ms  x96 "
              f"{d['step96_ms']:7.3f} ms  (t1 {d['t1_ms'] * 1e3:.1f} us)", flush=True)
    for k, e in S.get("a2a_steps", {}).items():
        print(f"  a2a  {k:20s} rows {e['a2a_rows_ms'] * 1e3:8.1f} us  routing {e['a2a_routing_ms'] * 1e3:7.1f} us  "
              f"coll/step {e['coll_step48_ms']:7.3f} ms  layer/step {e.get('layer_step48_ms', float('nan')):7.3f} ms",
              flush=True)
    for k in ("verdict_tp4_decode", "verdict_hc_tp4", "verdict_ep32_decode", "verdict_ep16_prefill", "ep16_decode"):
        if k in S:
            print(f"  {k}: {json.dumps(S[k])}", flush=True)
    for e in S.get("errors", []):
        print(f"  ERROR {e}", flush=True)
    print("=" * 100, flush=True)


# ------------------------------------------------------------------------------------------- main
def _group(target, cores, label, out, a, extra=None) -> int:
    hb = Path(common.fresh_tmp(f"hb_{label}_"))
    pack = dict(hb=str(hb), out=str(out / ROWS_FILE), iters=a.iters, repeats=a.repeats, warm=a.warm, label=label,
                cores=cores, **(extra or {}))
    t = time.time()
    print(f"PROGRESS group {label} cores={cores}", flush=True)
    rc = common.spawn_watched(target, cores, pack, hb, a.stall, label)
    print(f"[{label}] rc={rc} after {time.time() - t:.0f} s", flush=True)
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", default="topo,coll,a2a,hc")
    ap.add_argument("--ep", default="16", help="all-to-all groups, cores each, comma list (16 = 4 chips, 32 = 8)")
    ap.add_argument("--a2a-phases", default="dec,pre")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--stall", type=float, default=1200.0)
    ap.add_argument("--summarize", default=None, help="only summarize the rows in this directory")
    a = ap.parse_args()
    if a.summarize:
        S = summarize(Path(a.summarize))
        print_summary(S)
        return 0
    out = common.out_dir()
    parts = a.parts.split(",")
    eps = [int(e) for e in str(a.ep).split(",") if e]
    need = max(8 if "coll" in parts else 4, max(eps) if "a2a" in parts else 4)
    cores = common.job_cores(need)
    print(json.dumps(dict(probe="p0a", cores=cores, chips=common.chip_layout(cores), args=vars(a),
                          env=common.env_meta())), flush=True)
    rc_all = 0
    if "topo" in parts:
        topo = topology(cores)
        (out / "p0a_topology.json").write_text(json.dumps(topo, indent=1, default=str))
        print("TOPOLOGY " + json.dumps({k: topo[k] for k in ("job_devices", "cores_by_device",
                                                              "links_among_job_devices", "core_to_device_is_core_div_4",
                                                              "neuron_ls_ok")}, default=str), flush=True)
    if "coll" in parts:
        for grp, label in ((cores[:4], "tp4"), (cores[:8], "tp8")):
            rc_all = rc_all or _group(coll_rank, grp, label, out, a)
    if "a2a" in parts:
        for ep in eps:
            rc = _group(a2a_rank, cores[:ep], f"ep{ep}", out, a, dict(phases=a.a2a_phases.split(",")))
            rc_all = rc_all or rc
    if "hc" in parts:
        rc = _group(hc_rank, cores[:4], "hc_tp4", out, a)
        rc_all = rc_all or rc
    S = summarize(out)
    (out / "p0a_summary.json").write_text(json.dumps(S, indent=1, default=str))
    print_summary(S)
    print(f"P0A_EXIT {rc_all}", flush=True)
    return rc_all


if __name__ == "__main__":
    common.main_guard(main)
