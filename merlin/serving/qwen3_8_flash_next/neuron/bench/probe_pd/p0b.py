"""Plan 41 round 2 (Phase 0A follow-up): region entry of an engine-like decode loop, and the decode MoE glue.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd.p0b --parts topo,loop,glue --worlds 32,16
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd.p0b --summarize <dir with p0b_rows.jsonl>

Same rules as p0a: one process per LNC2 logical core, a gloo world, in-graph functional collectives, NRT system
profile only (no NTFF, no DGE notifications), neuronx-cc cwd in a fresh temp dir, a heartbeat watchdog.

loop  (a) Does the ~9 ms first-collective cost p0a saw at 32 ranks (4.4 ms at 16) recur every decode step? Each
      world (EP32 = the job's 32 cores on 8 chips, EP16 = its first 16) runs ONE region per step holding L layers of
      decode collectives, T = 192 tokens (S = T / world rows per rank, 4 S rows per TP4 group = chip):
          a = AR_tp4(h / 4); s = a[tp_rank S:(tp_rank + 1) S]; g = AG_world(s); c = RS_world(g / world);
          h = AR_tp4(onehot(tp_rank) * c)          (2 TP4 all-reduces + the AG / RS MoE path; identity on h, exact)
      with L = 0 / 1 / 24 / 48. Steps run back to back with NO gloo barrier between them (one before each run of
      K steps): "sync" = the engine's pattern, upload the step's ids (a small int tensor), launch, read back a small
      output (the sampled ids sync) whose value is checked and feeds the next ids; "async" = K launches back to back,
      read back at the end. EVERY rank profiles (system profile) and keeps its per-step host times; rank 0 merges:
      per step and rank the execution's start / end / device time, the cross-rank start and end skew, host wall time
      per step; steady state = steps >= 2. Per-layer cost and the per-step fixed cost from L = 24 vs 48.
glue  (b) The decode MoE glue at T = 192 on the all-gather / reduce-scatter path (probe_pd/glue.py): the layer
      AG -> route prep -> gather of the rank's pairs -> stand-in expert -> top-k weighted combine -> RS, real (j148)
      routing, P = the routes' no-drop pair cap. Validated against the float64 reference first (every rank); the NKI
      gather / gather-combine kernels (probe_pd/glue_nki.py) are self-tested against XLA and the CPU (non-zero exit on
      a mismatch, and their points are skipped). Chains of K = 1 / 17 layers per region (per layer = slope): the full
      layer, the same graph with identity collectives (AG -> repeat, RS -> own slice), one-part ablations with
      shape-equal static substitutes (prep from the host, gather -> copy, combine -> window sum, expert off), the
      scatter-add in bf16, the gather-combine (XLA and NKI), collectives with static glue, the stand-in alone; and the
      all-to-all path's integrated layer p0a timed (with and without the all-to-all, dispatch alone, combine alone).
stages (b') The round 2 resubmit (glue's one-part ablations were not additive): each glue stage alone as a chain with
      live outputs and a static control of the same chain shape (route prep: scatter vs the scatter-free one-hot
      matmul; pair gather: XLA vs NKI; combine: scatter-add fp32 / bf16, gather-combine XLA / NKI), and the full
      layer with the scatter-free prep (XLA and NKI glue, real and identity collectives).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import subprocess
import time
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common
from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import p0a

H = 2560
T_DEC = 192
LAYERS = 48
LOOP_LS = (0, 1, 24, 48)
KS_G = (1, 17)
ROWS_FILE = "p0b_rows.jsonl"
LOOP_FILE = "p0b_loop_r{rank}_w{world}.json"
EXPORT_WAVE = 8  # ranks exporting their profile at once
# p0a chained in-graph costs (us, j166 / j167 means) at the loop's sizes, for the "beyond the summed collectives" line
# (EP16: TP4 all-reduce of 4 S = 48 rows from p0a's all_reduce:w4 model, 15.3 us + bytes / 91.7 GB/s)
P0A_CHAINED_US = {32: dict(ar=16.6, ag=24.0, rs=50.8), 16: dict(ar=18.0, ag=17.9, rs=63.7)}


def tp_groups(world: int, tp: int, rank: int):
    """engine.make_groups' cells: contiguous TP groups, every rank creates every cell, the partition registered with
    the lite runtime's mesh registry (skipped where the runtime is absent: CPU tests)."""
    import torch.distributed as dist

    try:
        from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh
    except ImportError:
        register_mesh = None
    mesh = [list(range(g * tp, (g + 1) * tp)) for g in range(world // tp)]
    mine = None
    for cell in mesh:
        pg = dist.new_group(cell, backend="gloo")
        if rank in cell:
            if register_mesh is not None:
                register_mesh(pg.group_name, mesh)
            mine = pg
    return mine


# ------------------------------------------------------------------------------------------- (a) loop
def loop_layer(h, tpg, wg, tp_rank, onehot, world: int):
    """One decode layer's collectives, identity on h [4 S, H] (exact for |h| <= 7 integers)."""
    import torch.distributed._functional_collectives as fc

    S = h.shape[0] // 4
    a = fc.all_reduce(h * 0.25, "sum", tpg)
    s = a.view(4, S, -1).index_select(0, tp_rank)[0]
    g = fc.all_gather_tensor(s, 0, wg)
    c = fc.reduce_scatter_tensor(g * (1.0 / world), "sum", 0, wg)
    p = (onehot.view(4, 1, 1) * c.unsqueeze(0)).reshape(4 * S, -1)
    return fc.all_reduce(p, "sum", tpg)


def make_step(L: int, tpg, wg, tp_rank, onehot, world: int):
    def f(h, ids):
        h = h + (ids.view(-1, 1) < 0).to(h.dtype)  # + 0: the ids upload is a real input of the step
        for _ in range(L):
            h = loop_layer(h, tpg, wg, tp_rank, onehot, world)
        return h, h[:, :8].float().sum(-1)

    return f


def group_payload(rows: int, gid: int):
    import torch

    r = torch.arange(rows)[:, None]
    c = torch.arange(H)[None, :]
    return (((r * 3 + c * 5 + gid * 11) % 15) - 7).to(torch.bfloat16)


def _exec_records(trace_json: Path) -> dict:
    """{model: [[start_ns, end_ns, union_ms], ...] sorted by start} from an exported system trace."""
    from collections import defaultdict

    from merlin.serving.qwen3_8_flash_next.neuron.runtime import _union_ns

    events = json.loads(Path(trace_json).read_text())["trace_event"]
    by = defaultdict(list)
    for e in events:
        if e["name"] == "nc_exec_running":
            by[(e.get("model_name"), e["exec_id"])].append((e["timestamp"], e["timestamp"] + e["duration"]))
    out = defaultdict(list)
    for (model, _), sp in by.items():
        out[str(model)].append([min(s for s, _ in sp), max(t for _, t in sp), _union_ns(sp) / 1e6])
    return {m: sorted(v) for m, v in out.items()}


def _export_profile(prof: Path) -> dict:
    from merlin.serving.qwen3_8_flash_next.neuron.runtime import EXPLORER

    sessions = sorted(p for p in prof.glob("*/*") if p.is_dir())
    if len(sessions) != 1:
        raise RuntimeError(f"expected one profile session under {prof}, found {len(sessions)}")
    export = prof / "trace.json"
    subprocess.run([EXPLORER, "view", "-d", str(sessions[0]), "--output-format", "json", "--ignore-device-profile",
                    "--system-trace-filter-event-type", "nc_exec_running", "--output-file", str(export),
                    "--disable-ui", "--force"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                   timeout=900)
    return _exec_records(export)


def loop_rank(rank: int, world: int, pack: dict) -> None:
    import shutil

    beat = common.Beat(pack["hb"], rank)
    torch, dist, rt, wg, dev = p0a._setup_rank(rank, "p0b_loop")
    B = p0a.Bench(rank, world, beat, pack["out"], 1, 1, 1, pack["label"], pack["cores"])
    tpg = tp_groups(world, 4, rank)
    T = pack["T"]
    S = T // world
    tp_rank = torch.tensor([rank % 4], dtype=torch.int64).to(dev)
    onehot = (torch.arange(4) == rank % 4).to(torch.bfloat16).to(dev)
    h0 = group_payload(4 * S, rank // 4)
    expected = h0[:, :8].float().sum(-1)
    ids0 = (expected.long().abs() % 7)
    Ls, K, reps = pack["Ls"], pack["K"], pack["reps"]

    fns = {}
    for L in Ls:  # compile + first run (every rank), then warm
        beat(f"{pack['label']} loop L={L} compile+first run")
        B.barrier()
        fns[L] = rt.compile(make_step(L, tpg, wg, tp_rank, onehot, world))
        h, sm = fns[L](h0.to(dev), ids0.to(dev))
        got = sm.cpu()
        if not B.agree(bool(torch.equal(got, expected)) and bool(torch.equal(h.cpu(), h0))):
            raise RuntimeError(f"loop step L={L} is not the identity on some rank (collective layout broken)")
    for L in Ls:
        B.barrier()
        h = h0.to(dev)
        for _ in range(4):
            h, sm = fns[L](h, ids0.to(dev))
            sm.cpu()
    beat(f"{pack['label']} loop timed (every rank profiles)")
    prof = Path(common.fresh_tmp(f"p0b_prof_r{rank}_"))
    rtm = torch.classes.neuron.Runtime()
    recs, async_wall, bad = [], [], 0
    B.barrier()
    rtm.start_profiling(str(prof), ["system_profile"], [0], None, None)
    try:
        for L in Ls:
            f = fns[L]
            for mode in ("sync", "async"):
                for rep in range(reps):
                    B.barrier()
                    h = h0.to(dev)
                    if mode == "sync":
                        ids = ids0
                        for i in range(K):
                            tm, tr = time.monotonic_ns(), time.time_ns()
                            h, sm = f(h, ids.to(dev))
                            got = sm.cpu()
                            td = time.monotonic_ns()
                            bad += int(not torch.equal(got, expected))
                            ids = got.long().abs() % 7
                            recs.append([L, mode, rep, i, tm, tr, td])
                    else:
                        idd = ids0.to(dev)
                        sms = []
                        t_a = time.monotonic_ns()
                        for i in range(K):
                            tm, tr = time.monotonic_ns(), time.time_ns()
                            h, sm = f(h, idd)
                            sms.append(sm)
                            recs.append([L, mode, rep, i, tm, tr, None])
                        last = sms[-1].cpu()
                        async_wall.append([L, rep, (time.monotonic_ns() - t_a) / 1e6])
                        bad += int(not torch.equal(last, expected)) + sum(int(not torch.equal(s.cpu(), expected))
                                                                          for s in sms[:-1])
    finally:
        rtm.stop_profiling()
    beat(f"{pack['label']} loop export")
    execs, err = {}, None
    for wave in range(math.ceil(world / EXPORT_WAVE)):
        if rank // EXPORT_WAVE == wave:
            try:
                execs = _export_profile(prof)
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:500]}"
            shutil.rmtree(prof, ignore_errors=True)
        B.barrier()
    out = Path(pack["out"]).parent / LOOP_FILE.format(rank=rank, world=world)
    out.write_text(json.dumps(dict(rank=rank, world=world, recs=recs, async_wall=async_wall, execs=execs,
                                   export_error=err, bad_steps=bad, Ls=list(Ls), K=K, reps=reps)))
    if not B.agree(bad == 0):
        raise RuntimeError(f"loop readback mismatch on some rank (rank {rank}: {bad} bad steps)")
    B.barrier()
    if rank == 0:
        files = [Path(pack["out"]).parent / LOOP_FILE.format(rank=r, world=world) for r in range(world)]
        res = analyze_loop([json.loads(p.read_text()) for p in files])
        B.row(name="loop", part="loop", T=T, S=S, K=K, reps=reps, **res)
    B.barrier()


def _med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def analyze_loop(ranks: list[dict]) -> dict:
    """Merge every rank's loop file: per (L, mode) the per-step execution times across ranks."""
    Ls, K, reps = ranks[0]["Ls"], ranks[0]["K"], ranks[0]["reps"]
    n_per_L = 2 * reps * K
    per_rank = {}
    problems = []
    for d in ranks:
        r = d["rank"]
        if d.get("export_error"):
            problems.append(f"rank {r}: {d['export_error']}")
            continue
        models = [(v[0][0], m, v) for m, v in d["execs"].items() if len(v) == n_per_L]
        others = {m: len(v) for m, v in d["execs"].items() if len(v) != n_per_L}
        if len(models) != len(Ls):
            # j172: the system trace carries no model name (every execution under None); the timed executions are
            # then the one model with all len(Ls) * n_per_L of them, in launch order
            whole = [v for v in d["execs"].values() if len(v) == len(Ls) * n_per_L]
            if len(whole) != 1:
                problems.append(f"rank {r}: {len(models)} models with {n_per_L} executions (others {others})")
                continue
            v = sorted(whole[0])
            models = [(v[n * n_per_L][0], f"L{L}", v[n * n_per_L:(n + 1) * n_per_L]) for n, L in enumerate(Ls)]
        models.sort()
        ex = {}
        for L, (_, _, v) in zip(Ls, models):
            j = 0
            for mode in ("sync", "async"):
                for rep in range(reps):
                    for i in range(K):
                        ex[(L, mode, rep, i)] = v[j]
                        j += 1
        host = {(L, mode, rep, i): (tm, tr, td) for L, mode, rep, i, tm, tr, td in d["recs"]}
        per_rank[r] = (ex, host)
    out = dict(ranks_ok=len(per_rank), ranks=len(ranks), problems=problems, by=[])
    if not per_rank:
        return out
    rs = sorted(per_rank)
    # host clock vs profile clock (per rank, sync steps): which of monotonic / realtime the profile timestamps follow
    offs = {}
    for r in rs:
        ex, host = per_rank[r]
        dm = [ex[k][0] - host[k][0] for k in ex if k[1] == "sync"]
        dr = [ex[k][0] - host[k][1] for k in ex if k[1] == "sync"]
        offs[r] = dict(mono_ms=_med(dm) / 1e6, real_ms=_med(dr) / 1e6)
    out["profile_minus_host_launch_ms_rank0"] = offs[rs[0]]
    for L in Ls:
        for mode in ("sync", "async"):
            steps = []
            for rep in range(reps):
                for i in range(K):
                    k = (L, mode, rep, i)
                    st = [per_rank[r][0][k][0] for r in rs]
                    en = [per_rank[r][0][k][1] for r in rs]
                    dv = [per_rank[r][0][k][2] for r in rs]
                    wall = [(per_rank[r][1][k][2] - per_rank[r][1][k][0]) / 1e6 for r in rs
                            if per_rank[r][1][k][2] is not None]
                    nxt = (L, mode, rep, i + 1)
                    gap = ([(per_rank[r][0][nxt][0] - per_rank[r][0][k][1]) / 1e6 for r in rs] if i + 1 < K else [])
                    per = ([(per_rank[r][1][nxt][0] - per_rank[r][1][k][0]) / 1e6 for r in rs] if i + 1 < K else [])
                    # cross-rank skew from the HOST clock (CLOCK_MONOTONIC is system-wide). j172: the profiles'
                    # timestamps carry a per-process offset (up to 9 ms at 32 ranks, ~0.29 ms per rank), so the
                    # prof_* skews below compare clocks, not events; only per-rank durations and gaps are valid.
                    hl = [per_rank[r][1][k][0] for r in rs]
                    hd = [per_rank[r][1][k][2] for r in rs if per_rank[r][1][k][2] is not None]
                    steps.append(dict(rep=rep, i=i, host_launch_skew_ms=(max(hl) - min(hl)) / 1e6,
                                      host_done_skew_ms=(max(hd) - min(hd)) / 1e6 if hd else None,
                                      prof_start_skew_ms=(max(st) - min(st)) / 1e6,
                                      prof_end_skew_ms=(max(en) - min(en)) / 1e6, dev_min_ms=min(dv),
                                      dev_max_ms=max(dv),
                                      dev_med_ms=statistics.median(dv), dev_rank0_ms=dv[0],
                                      prof_span_ms=(max(en) - min(st)) / 1e6, wall_med_ms=_med(wall),
                                      wall_max_ms=max(wall) if wall else None, gap_med_ms=_med(gap),
                                      launch_period_med_ms=_med(per)))
            steady = [s for s in steps if s["i"] >= 2]
            first = [s for s in steps if s["i"] == 0]
            keys = ("host_launch_skew_ms", "host_done_skew_ms", "prof_start_skew_ms", "prof_end_skew_ms", "dev_min_ms",
                    "dev_max_ms", "dev_med_ms", "dev_rank0_ms", "prof_span_ms", "wall_med_ms", "wall_max_ms",
                    "gap_med_ms", "launch_period_med_ms")
            e = dict(L=L, mode=mode, steady={k: _med([s[k] for s in steady]) for k in keys},
                     steady_p90_dev_max_ms=sorted(s["dev_max_ms"] for s in steady)[int(0.9 * (len(steady) - 1))],
                     first={k: _med([s[k] for s in first]) for k in keys},
                     second={k: _med([s[k] for s in steps if s["i"] == 1]) for k in keys})
            out["by"].append(e)
    walls = {}
    for d in ranks:
        for L, rep, ms in d.get("async_wall", []):
            walls.setdefault(L, []).append(ms / K)
    out["async_wall_per_step_ms"] = {str(L): _med(v) for L, v in walls.items()}
    # fit: steady device time per step = fixed + L * per_layer, from L = 24 and 48
    for mode in ("sync", "async"):
        for key in ("dev_max_ms", "dev_min_ms"):
            v = {e["L"]: e["steady"][key] for e in out["by"] if e["mode"] == mode}
            if 24 in v and 48 in v and v[24] is not None and v[48] is not None:
                per = (v[48] - v[24]) / 24
                out[f"fit_{mode}_{key}"] = dict(per_layer_us=per * 1e3, fixed_ms=v[48] - 48 * per,
                                                L0_ms=v.get(0), L1_ms=v.get(1))
    return out


# ------------------------------------------------------------------------------------------- (b) glue
def glue_rank(rank: int, world: int, pack: dict) -> None:
    beat = common.Beat(pack["hb"], rank)
    torch, dist, rt, wg, dev = p0a._setup_rank(rank, "p0b_glue")
    import torch.distributed._functional_collectives as fc

    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import a2a as A
    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import glue as G
    from merlin.serving.qwen3_8_flash_next.neuron.engine.program import a2a_combine, a2a_dispatch

    B = p0a.Bench(rank, world, beat, pack["out"], pack["iters"], pack["repeats"], pack["warm"], pack["label"],
                  pack["cores"])
    bf = torch.bfloat16
    T = pack["T"]
    S, EL = T // world, G.E // world
    tid_all = A.draw_routes("real", T, LAYERS, seed=4242, rows=A.real_rows())  # [48, T, K]
    tw_all = A.gate_weights(tid_all, seed=43)
    P = G.pair_cap(tid_all, world)
    pairs = G.local_pairs(tid_all, world)
    x_all = A.payload(T, H)
    x = x_all[rank * S:(rank + 1) * S].contiguous().to(dev)
    e0 = torch.tensor([rank * EL], dtype=torch.int64).to(dev)
    rank_t = torch.tensor([rank], dtype=torch.int64).to(dev)
    host = [G.route_prep(tid_all[j], tw_all[j], rank * EL, EL, P) for j in range(LAYERS)]
    dh = [torch.stack([h[i] for h in host]).to(dev) for i in range(4)]  # tok / wp / lid / slot, [48, ...]
    dtid, dtw = tid_all.to(dev), tw_all.to(dev)
    B.row(name="glue_setup", part="glue", T=T, S=S, EL=EL, P=P, pairs_mean=float(pairs.float().mean()),
          pairs_max=int(pairs.max()), routes_src_sha256=A.ROUTES_SRC_SHA256)

    def ag(v):
        return fc.all_gather_tensor(v, 0, wg)

    def rs(c):
        return fc.reduce_scatter_tensor(c, "sum", 0, wg)

    def ag_id(v):
        return v.repeat(world, 1)

    def rs_id(c):
        return c.view(world, S, -1).index_select(0, rank_t)[0]

    rel = lambda a, b: float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))  # noqa: E731
    failures = []

    # ---- NKI self-test (exit non-zero on a mismatch; its points are skipped)
    nki_ok = bool(G._K)
    nki_res = {}
    if nki_ok:
        beat(f"{pack['label']} glue NKI self-test")
        xd_all = x_all.to(dev)
        tok0 = host[0][0].to(dev)  # every operand built on the CPU, then moved (no eager device ops)
        adv = (torch.arange(P, dtype=torch.int64).flip(0) % (T + 1)).to(dev)  # reversed, pads included
        try:
            gx = rt.compile(lambda a, t: G.gather_xla(a, t))
            gn = rt.compile(lambda a, t: G.gather_nki(a, t))
            ok_g = all(torch.equal(gn(xd_all, t).cpu(), gx(xd_all, t).cpu()) for t in (tok0, adv))
            yv = (torch.randn(P, H, generator=torch.Generator().manual_seed(5)) * 3).to(bf)
            slot0, tw0 = host[0][3], tw_all[0]
            cn = rt.compile(lambda y, s, w: G.combine_gather_nki(y, s, w))
            cx = rt.compile(lambda y, s, w: G.combine_gather(y, s, w))
            slot0_d, tw0_d = slot0.to(dev), tw0.to(dev)
            got_n = cn(yv.to(dev), slot0_d, tw0_d).cpu()
            got_x = cx(yv.to(dev), slot0_d, tw0_d).cpu()
            yp = G.pad_row(yv).float()
            seq = torch.zeros(T, H)
            for j in range(G.K):
                seq = seq + yp[slot0[:, j]] * tw0[:, j:j + 1]
            ok_c = bool(torch.equal(got_n, seq.to(bf))) or rel(got_n, seq) < 1e-3
            nki_res = dict(gather_bitwise=ok_g, gcomb_bitwise_vs_cpu_seq=bool(torch.equal(got_n, seq.to(bf))),
                           gcomb_rel_vs_cpu=rel(got_n, seq), gcomb_rel_nki_vs_xla=rel(got_n, got_x.float()),
                           xla_gc_rel_vs_cpu=rel(got_x, seq))
            nki_ok = ok_g and ok_c
        except Exception as e:  # noqa: BLE001
            nki_ok, nki_res = False, dict(error=f"{type(e).__name__}: {str(e)[:800]}")
        nki_ok = B.agree(nki_ok)
    B.row(name="glue_nki_selftest", part="glue", ok=nki_ok, **nki_res)
    if not nki_ok:
        failures.append(f"NKI self-test: {nki_res}")

    # ---- validation of the full layer (real collectives) against the float64 reference, layer 0, every rank
    ref = G.reference_out(x_all, tid_all[0], tw_all[0], world)[rank * S:(rank + 1) * S]
    for impl in ("xla", "xla_scat16", "xla_gc") + (("nki",) if nki_ok else ()):
        beat(f"{pack['label']} glue validate {impl}")
        B.barrier()
        err = None
        try:
            f1 = rt.compile(lambda a, ti, tw, impl=impl: G.moe_layer(a, ti, tw, e0, EL, P, ag, rs, impl))
            got = f1(x, tid_all[0].to(dev), tw_all[0].to(dev)).cpu()
            e = rel(got, ref)
        except Exception as ex:  # noqa: BLE001
            e, err = float("inf"), f"{type(ex).__name__}: {str(ex)[:800]}"
        t = torch.tensor([e if math.isfinite(e) else 1e9], dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        tol = 3e-2 if impl == "xla_scat16" else 1.5e-2
        ok = float(t) <= tol
        B.row(name="glue_validate", part="glue", impl=impl, max_rel_err=float(t), tol=tol, ok=ok, error=err)
        if not ok and impl != "xla_scat16":
            failures.append(f"validate {impl}: max rel err {float(t)} > {tol} ({err})")
    if any(f.startswith("validate xla:") for f in failures):
        raise RuntimeError(f"glue layer validation failed: {failures}")

    # ---- timing: chains of K layers (layer j's routing), per layer = (t17 - t1) / 16
    pts = [("full_xla", "xla", True), ("id_xla", "xla", False), ("id_prep_host", "prep_host", False),
           ("id_gather_static", "gather_static", False), ("id_combine_static", "combine_static", False),
           ("id_expert_off", "expert_off", False), ("id_scat16", "xla_scat16", False), ("id_gc", "xla_gc", False),
           ("id_all_static", "all_static", False), ("coll_only", "all_static", True), ("full_gc", "xla_gc", True)]
    if nki_ok:
        pts += [("id_nki", "nki", False), ("full_nki", "nki", True)]
    for name, impl, real in pts:
        def make(kk, impl=impl, real=real):
            def f(a, ti, tw, htok, hwp, hlid, hslot):
                for j in range(kk):
                    a = G.moe_layer(a, ti[j], tw[j], e0, EL, P, ag if real else ag_id, rs if real else rs_id, impl,
                                    host=(htok[j], hwp[j], hlid[j], hslot[j]))
                return a

            return f

        fns = {kk: rt.compile(make(kk)) for kk in KS_G}
        B.run(f"g_{name}", fns, (x, dtid, dtw, *dh), part="glue", impl=impl, collectives=real, T=T, P=P)
        del fns
        gc.collect()

    def standin_chain(kk):
        def f(y, hlid):
            for j in range(kk):
                y = G.standin(y, hlid[j])
            return y

        return f

    yb = torch.full((P, H), 3.0, dtype=bf).to(dev)
    fns = {kk: rt.compile(standin_chain(kk)) for kk in KS_G}
    B.run("g_standin_alone", fns, (yb, dh[2]), part="glue", impl="standin", collectives=False, T=T, P=P)
    del fns

    # ---- the all-to-all path's integrated layer (p0a), split: dispatch alone, combine alone, with / without a2a
    def a2a_fn(v):
        return fc.all_to_all_single(v, None, None, wg)

    rank_f = torch.tensor([float(rank)], dtype=torch.float32).to(dev)
    mine = slice(rank * S, (rank + 1) * S)
    tids_m, tws_m = tid_all[:, mine].contiguous().to(dev), tw_all[:, mine].contiguous().to(dev)
    idx_host = torch.stack([a2a_dispatch(x_all[mine], None, None, EL, world, S,
                                         lambda p_, g_, j=j: (tw_all[j, mine], tid_all[j, mine], None))[2]
                            for j in range(max(KS_G))]).to(dev)

    def a2a_layer_chain(kk, coll):
        def f(a, ti, tw):
            for j in range(kk):
                a = (A.layer(a, ti[j], tw[j], rank_f, world, S, coll) * 0.1).to(bf)
            return a

        return f

    def dispatch_chain(kk):
        def f(a, ti, tw):
            rrs, idxs = [], []
            for j in range(kk):
                xs, rr, idx = a2a_dispatch(a, None, None, EL, world, S, lambda p_, g_, j=j: (tw[j], ti[j], None))
                rrs.append(rr)
                idxs.append(idx)
                a = (xs.view(world, S, -1).float().sum(0) * (1.0 / world)).to(bf)
            return a, torch.stack(rrs), torch.stack(idxs)

        return f

    def combine_chain(kk):
        def f(y, idx):
            for j in range(kk):
                y = a2a_combine(y, idx[j], S).to(bf).repeat(world, 1)
            return y

        return f

    yb2 = torch.full((world * S, H), 2.0, dtype=bf).to(dev)
    for name, maker, args in (("a2a_layer", lambda kk: a2a_layer_chain(kk, a2a_fn), (x, tids_m, tws_m)),
                              ("a2a_layer_id", lambda kk: a2a_layer_chain(kk, lambda v: v), (x, tids_m, tws_m)),
                              ("a2a_dispatch", dispatch_chain, (x, tids_m, tws_m)),
                              ("a2a_combine", combine_chain, (yb2, idx_host))):
        fns = {kk: rt.compile(maker(kk)) for kk in KS_G}
        B.run(f"g_{name}", fns, args, part="glue", impl=name, collectives=name == "a2a_layer", T=T, cap=S)
        del fns
        gc.collect()
    if failures:
        B.row(name="glue_failures", part="glue", failures=failures)
        raise RuntimeError(f"glue: {failures}")


# ------------------------------------------------------------------------------------------- (b') stages
def stages_rank(rank: int, world: int, pack: dict) -> None:
    """Round 2 resubmit (named cause: j172's one-part ablations were not additive: a static substitute changed how
    XLA lowered the remaining scatters, giving a NEGATIVE gather delta and a prep delta larger than a graph that
    contains the prep). Each stage is timed alone as a chain with live outputs and a static control of the same
    chain shape (stage cost = chain - control); then the full layer with the scatter-free prep."""
    beat = common.Beat(pack["hb"], rank)
    torch, dist, rt, wg, dev = p0a._setup_rank(rank, "p0b_stages")
    import torch.distributed._functional_collectives as fc

    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import a2a as A
    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import glue as G

    B = p0a.Bench(rank, world, beat, pack["out"], pack["iters"], pack["repeats"], pack["warm"], pack["label"],
                  pack["cores"])
    bf = torch.bfloat16
    T = pack["T"]
    S, EL = T // world, G.E // world
    tid_all = A.draw_routes("real", T, LAYERS, seed=4242, rows=A.real_rows())  # j172's routes
    tw_all = A.gate_weights(tid_all, seed=43)
    P = G.pair_cap(tid_all, world)
    x_all = A.payload(T, H)
    x = x_all[rank * S:(rank + 1) * S].contiguous().to(dev)
    e0 = torch.tensor([rank * EL], dtype=torch.int64).to(dev)
    rank_t = torch.tensor([rank], dtype=torch.int64).to(dev)
    host = [G.route_prep(tid_all[j], tw_all[j], rank * EL, EL, P) for j in range(LAYERS)]
    dh = [torch.stack([h[i] for h in host]).to(dev) for i in range(4)]  # tok / wp / lid / slot, [48, ...]
    dtid, dtw = tid_all.to(dev), tw_all.to(dev)
    rel = lambda a, b: float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))  # noqa: E731
    failures = []

    def ag(v):
        return fc.all_gather_tensor(v, 0, wg)

    def rs(c):
        return fc.reduce_scatter_tensor(c, "sum", 0, wg)

    def ag_id(v):
        return v.repeat(world, 1)

    def rs_id(c):
        return c.view(world, S, -1).index_select(0, rank_t)[0]

    # ---- the scatter-free prep against the scatter prep (host), layer 0, every rank
    beat(f"{pack['label']} stages validate onehot prep")
    f_oh = rt.compile(lambda ti, tw: G.route_prep_onehot(ti, tw, e0, EL, P))
    got = [t.cpu() for t in f_oh(tid_all[0].to(dev), tw_all[0].to(dev))]
    ok_idx = all(torch.equal(a, b) for a, b in zip((got[0], got[2], got[3]), (host[0][0], host[0][2], host[0][3])))
    e_w = rel(got[1], host[0][1])
    ok = B.agree(ok_idx and e_w < 1e-4)
    B.row(name="stages_onehot_validate", part="stages", ok=ok, indices_bitwise=ok_idx, wp_rel_err=e_w)
    if not ok:
        failures.append(f"onehot prep: indices bitwise {ok_idx}, wp rel {e_w}")
    ref = G.reference_out(x_all, tid_all[0], tw_all[0], world)[rank * S:(rank + 1) * S]
    for impl in ("xla_onehot", "nki_onehot"):
        f1 = rt.compile(lambda a, ti, tw, impl=impl: G.moe_layer(a, ti, tw, e0, EL, P, ag, rs, impl))
        t = torch.tensor([rel(f1(x, tid_all[0].to(dev), tw_all[0].to(dev)).cpu(), ref)], dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        B.row(name="stages_layer_validate", part="stages", impl=impl, max_rel_err=float(t), ok=float(t) <= 1.5e-2)
        if float(t) > 1.5e-2:
            failures.append(f"layer {impl}: max rel err {float(t)}")
    if failures:
        B.row(name="stages_failures", part="stages", failures=failures)
        raise RuntimeError(f"stages: {failures}")

    def run(name, step, args, **meta):
        fns = {kk: rt.compile(step(kk)) for kk in KS_G}
        B.run(f"s_{name}", fns, args, part="stages", T=T, P=P, **meta)
        del fns
        gc.collect()

    # ---- route prep alone (every output returned: live)
    for name, fn in (("prep_scatter", G.route_prep), ("prep_onehot", G.route_prep_onehot)):
        def step(kk, fn=fn):
            def f(ti, tw):
                outs = [fn(ti[j], tw[j], e0, EL, P) for j in range(kk)]
                return tuple(torch.stack([o[i] for o in outs]) for i in range(4))

            return f

        run(name, step, (dtid, dtw), stage="prep")

    # ---- gather of the pair rows: x [T, H] -> rows [P, H] -> window sum back to [T, H]; control = static copy
    for name, gat in (("rows_ctrl", None), ("gather_xla", G.gather_xla), ("gather_nki", G.gather_nki)):
        def step(kk, gat=gat):
            def f(a, htok):
                for j in range(kk):
                    rows = G.gather_static(a, P) if gat is None else gat(a, htok[j])
                    a = G.combine_static(rows, T)
                return a

            return f

        run(name, step, (x_all.to(dev), dh[0]), stage="gather")

    # ---- combine: y [P, H] -> [T, H] -> static copy back to [P, H]; control = window sum
    combs = (("comb_ctrl", lambda y, j, ht, hw, hs, tw: G.combine_static(y, T)),
             ("comb_scat32", lambda y, j, ht, hw, hs, tw: G.combine_scatter(y, ht[j], hw[j], T, torch.float32)),
             ("comb_scat16", lambda y, j, ht, hw, hs, tw: G.combine_scatter(y, ht[j], hw[j], T, torch.bfloat16)),
             ("comb_gc_xla", lambda y, j, ht, hw, hs, tw: G.combine_gather(y, hs[j], tw[j])),
             ("comb_gc_nki", lambda y, j, ht, hw, hs, tw: G.combine_gather_nki(y, hs[j], tw[j])))
    yb = (torch.randn(P, H, generator=torch.Generator().manual_seed(11)) * 0.5).to(bf).to(dev)
    for name, comb in combs:
        def step(kk, comb=comb):
            def f(y, ht, hw, hs, tw):
                for j in range(kk):
                    y = G.gather_static(comb(y, j, ht, hw, hs, tw), P)
                return y

            return f

        run(name, step, (yb, dh[0], dh[1], dh[3], dtw), stage="combine")

    # ---- full layers with the scatter-free prep (real and identity collectives)
    for name, impl, real in (("full_nki_onehot", "nki_onehot", True), ("id_nki_onehot", "nki_onehot", False),
                             ("full_xla_onehot", "xla_onehot", True), ("id_xla_onehot", "xla_onehot", False)):
        def step(kk, impl=impl, real=real):
            def f(a, ti, tw):
                for j in range(kk):
                    a = G.moe_layer(a, ti[j], tw[j], e0, EL, P, ag if real else ag_id, rs if real else rs_id, impl)
                return a

            return f

        run(name, step, (x, dtid, dtw), stage="layer", impl=impl, collectives=real)


# ------------------------------------------------------------------------------------------- summary
def _per_layer_us(r) -> float:
    t = r["t_ms"]
    return (t[str(max(KS_G))] - t[str(min(KS_G))]) / (max(KS_G) - min(KS_G)) * 1e3


def summarize(out_dir: Path) -> dict:
    rows = []
    for f in sorted(out_dir.glob(ROWS_FILE)):
        rows += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    S = dict(errors=[{k: r.get(k) for k in ("group", "name", "error")} for r in rows if r.get("error")])
    # (a) loop (recomputed from the per-rank files when present: the analysis may have changed since the run)
    for r in rows:
        if r.get("name") == "loop":
            files = sorted(out_dir.glob(LOOP_FILE.format(rank="*", world=r["world"])))
            if len(files) == r["world"]:
                r.update(analyze_loop([json.loads(f.read_text()) for f in files]))
    loops = {}
    for r in rows:
        if r.get("name") != "loop":
            continue
        w = r["world"]
        e = dict(ranks_ok=r["ranks_ok"], ranks=r["ranks"], problems=r["problems"])
        for b in r["by"]:
            e[f"L{b['L']}_{b['mode']}"] = dict(steady=b["steady"], first=b["first"], second=b["second"],
                                               steady_p90_dev_max_ms=b["steady_p90_dev_max_ms"])
        for k, v in r.items():
            if k.startswith("fit_") or k in ("async_wall_per_step_ms", "profile_minus_host_launch_ms_rank0"):
                e[k] = v
        c = P0A_CHAINED_US.get(w)
        if c:
            e["p0a_chained_layer_us"] = 2 * c["ar"] + c["ag"] + c["rs"]
        st = e.get("L48_sync", {}).get("steady", {})
        if st.get("dev_max_ms") is not None:
            e["verdict"] = dict(
                steady_step_dev_max_ms=st["dev_max_ms"], steady_step_wall_ms=st.get("wall_med_ms"),
                first_step_dev_max_ms=e["L48_sync"]["first"]["dev_max_ms"],
                first_step_host_launch_skew_ms=e["L48_sync"]["first"]["host_launch_skew_ms"],
                steady_host_launch_skew_ms=st["host_launch_skew_ms"],
                first_step_extra_ms=e["L48_sync"]["first"]["dev_max_ms"] - st["dev_max_ms"],
                steady_async_dev_ms=e.get("L48_async", {}).get("steady", {}).get("dev_max_ms"),
                beyond_p0a_chained_ms=(st["dev_max_ms"] - 48 * e["p0a_chained_layer_us"] / 1e3) if c else None,
                fixed_ms_from_fit=e.get("fit_sync_dev_max_ms", {}).get("fixed_ms"))
        loops[f"ep{w}"] = e
    S["loop"] = loops
    # (b) glue
    glue = {}
    for r in rows:
        if r.get("part") != "glue":
            continue
        g = glue.setdefault(f"ep{r['world']}", dict(points={}))
        if r["name"] in ("glue_setup", "glue_nki_selftest"):
            g[r["name"]] = {k: v for k, v in r.items() if k not in ("group", "world", "cores", "chips", "time")}
        elif r["name"] == "glue_validate":
            g.setdefault("validate", {})[r["impl"]] = dict(max_rel_err=r["max_rel_err"], ok=r["ok"])
        elif "t_ms" in r:
            g["points"][r["name"][2:]] = dict(per_layer_us=_per_layer_us(r), t1_ms=r["t_ms"][str(min(KS_G))])
    for g in glue.values():
        p = {k: v["per_layer_us"] for k, v in g["points"].items()}
        if "id_xla" in p:
            base = p["id_xla"]
            sp = {}
            for part, ab in (("route_prep", "id_prep_host"), ("gather_xla", "id_gather_static"),
                             ("combine_scatter_fp32", "id_combine_static"), ("standin_expert", "id_expert_off")):
                if ab in p:
                    sp[part] = base - p[ab]
            if "id_combine_static" in p:
                for part, v in (("combine_scatter_bf16", "id_scat16"), ("combine_gather_xla", "id_gc"),
                                ("gather_plus_combine_nki", "id_nki")):
                    if v in p:
                        sp[part] = p[v] - p["id_combine_static"]
            sp["identity_layer"] = base
            sp["identity_floor_all_static"] = p.get("id_all_static")
            g["split_us"] = sp
        g["layer_us"] = {k: p.get(k) for k in ("full_xla", "full_gc", "full_nki", "coll_only")}
        g["step48_ms"] = {k: (v * LAYERS / 1e3 if v is not None else None) for k, v in g["layer_us"].items()}
        g["a2a_path_us"] = {k: p.get(k) for k in ("a2a_layer", "a2a_layer_id", "a2a_dispatch", "a2a_combine")}
        g["standin_alone_us"] = p.get("standin_alone")
    S["glue"] = glue
    # (b') stages (round 2 resubmit): stage = chain - its static control
    stages = {}
    for r in rows:
        if r.get("part") != "stages":
            continue
        g = stages.setdefault(f"ep{r['world']}", dict(points={}))
        if "t_ms" in r:
            g["points"][r["name"][2:]] = _per_layer_us(r)
        elif r["name"] in ("stages_onehot_validate", "stages_layer_validate"):
            g.setdefault("validate", []).append({k: v for k, v in r.items() if k in ("name", "impl", "ok",
                                                                                     "max_rel_err", "wp_rel_err",
                                                                                     "indices_bitwise")})
    for g in stages.values():
        p = g["points"]
        st = {k: p[k] for k in ("prep_scatter", "prep_onehot") if k in p}
        for k in ("gather_xla", "gather_nki"):
            if k in p and "rows_ctrl" in p:
                st[k] = p[k] - p["rows_ctrl"]
        for k in ("comb_scat32", "comb_scat16", "comb_gc_xla", "comb_gc_nki"):
            if k in p and "comb_ctrl" in p:
                st[k] = p[k] - p["comb_ctrl"]
        g["stage_us"] = st
        g["layer_us"] = {k: p.get(k) for k in ("full_nki_onehot", "id_nki_onehot", "full_xla_onehot",
                                               "id_xla_onehot")}
        g["step48_ms"] = {k: (v * LAYERS / 1e3 if v is not None else None) for k, v in g["layer_us"].items()}
    S["stages"] = stages
    return S


def print_summary(S: dict) -> None:
    print("=" * 100, flush=True)
    print("P0B SUMMARY (device ms from the NRT system profiles; see p0b_summary.json)", flush=True)
    for w, e in S.get("loop", {}).items():
        print(f"  loop {w}: ranks ok {e['ranks_ok']}/{e['ranks']} {e['problems'] or ''}", flush=True)
        for key in sorted(k for k in e if k.startswith("L")):
            st, fi = e[key]["steady"], e[key]["first"]
            print(f"    {key:10s} steady dev max {st['dev_max_ms']:.3f} min {st['dev_min_ms']:.3f} host launch skew "
                  f"{st['host_launch_skew_ms']:.3f} wall {st['wall_med_ms'] or float('nan'):.3f}"
                  f" gap {st['gap_med_ms'] or float('nan'):.3f} | first dev max {fi['dev_max_ms']:.3f} skew "
                  f"{fi['host_launch_skew_ms']:.3f}", flush=True)
        for k in sorted(k for k in e if k.startswith("fit_")):
            print(f"    {k}: {json.dumps(e[k])}", flush=True)
        if "verdict" in e:
            print(f"    verdict: {json.dumps(e['verdict'])}", flush=True)
    for w, g in S.get("glue", {}).items():
        print(f"  glue {w}: P={g.get('glue_setup', {}).get('P')} validate {g.get('validate')} nki "
              f"{g.get('glue_nki_selftest', {}).get('ok')}", flush=True)
        sp = {k: round(v, 1) if v is not None else None for k, v in g.get("split_us", {}).items()}
        print(f"    split us/layer: {json.dumps(sp)}", flush=True)
        print(f"    layer us: {json.dumps(g['layer_us'])}  step48 ms: {json.dumps(g['step48_ms'])}", flush=True)
        print(f"    a2a path us: {json.dumps(g['a2a_path_us'])}  standin alone {g['standin_alone_us']}", flush=True)
    for w, g in S.get("stages", {}).items():
        print(f"  stages {w}: validate {g.get('validate')}", flush=True)
        print(f"    stage us/layer: {json.dumps({k: round(v, 1) for k, v in g['stage_us'].items()})}", flush=True)
        print(f"    layer us: {json.dumps(g['layer_us'])}  step48 ms: {json.dumps(g['step48_ms'])}", flush=True)
    for e in S.get("errors", []):
        print(f"  ERROR {e}", flush=True)
    print("=" * 100, flush=True)


# ------------------------------------------------------------------------------------------- main
def _group(target, cores, label, out, a, extra=None) -> int:
    hb = Path(common.fresh_tmp(f"hb_{label}_"))
    pack = dict(hb=str(hb), out=str(out / ROWS_FILE), iters=a.iters, repeats=a.repeats, warm=a.warm, label=label,
                cores=cores, T=T_DEC, **(extra or {}))
    t = time.time()
    print(f"PROGRESS group {label} cores={cores}", flush=True)
    rc = common.spawn_watched(target, cores, pack, hb, a.stall, label)
    print(f"[{label}] rc={rc} after {time.time() - t:.0f} s", flush=True)
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", default="topo,loop,glue")
    ap.add_argument("--worlds", default="32,16")
    ap.add_argument("--loop-k", type=int, default=40)
    ap.add_argument("--loop-reps", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--stall", type=float, default=1500.0)
    ap.add_argument("--summarize", default=None, help="only summarize the rows in this directory")
    a = ap.parse_args()
    if a.summarize:
        print_summary(summarize(Path(a.summarize)))
        return 0
    out = common.out_dir()
    parts = a.parts.split(",")
    worlds = [int(w) for w in a.worlds.split(",") if w]
    cores = common.job_cores(max(worlds))
    print(json.dumps(dict(probe="p0b", cores=cores, chips=common.chip_layout(cores), args=vars(a),
                          env=common.env_meta())), flush=True)
    rc_all = 0
    if "topo" in parts:
        topo = p0a.topology(cores)
        (out / "p0b_topology.json").write_text(json.dumps(topo, indent=1, default=str))
        print("TOPOLOGY " + json.dumps({k: topo[k] for k in ("job_devices", "cores_by_device",
                                                              "core_to_device_is_core_div_4", "neuron_ls_ok")},
                                       default=str), flush=True)
    if "loop" in parts:
        for w in worlds:
            rc = _group(loop_rank, cores[:w], f"loop_ep{w}", out, a, dict(Ls=LOOP_LS, K=a.loop_k, reps=a.loop_reps))
            rc_all = rc_all or rc
    if "glue" in parts:
        for w in worlds:
            rc = _group(glue_rank, cores[:w], f"glue_ep{w}", out, a)
            rc_all = rc_all or rc
    if "stages" in parts:
        for w in worlds:
            rc = _group(stages_rank, cores[:w], f"stages_ep{w}", out, a)
            rc_all = rc_all or rc
    S = summarize(out)
    (out / "p0b_summary.json").write_text(json.dumps(S, indent=1, default=str))
    print_summary(S)
    print(f"P0B_EXIT {rc_all}", flush=True)
    return rc_all


if __name__ == "__main__":
    common.main_guard(main)
