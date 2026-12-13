"""Plan 50 (round 2): the fused NKI decode MoE layer (ops/moe_decode_fused_nki.py, gu numerics) at T = 192 between
the all-gather and the reduce-scatter, EP32 then EP16, against round 1's kernel (ops/moe_decode_fused_r1_nki.py, j189:
454 us per layer at EP32) and today's best real-expert path in the same job.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd.p50 --worlds 32,16
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd.p50 --summarize <dir with p50_rows.jsonl>

Same rules as p0a / p0b: one process per LNC2 logical core, a gloo world, in-graph functional collectives, NRT system
profile only (no NTFF, no DGE notifications), neuronx-cc cwd in a fresh temp dir, a heartbeat watchdog, one
synchronous execution at a time (rt.wait after each).

Every rank holds its E_L = 512 / world experts of --layer (the FP8 checkpoint, bench_moe_fp8.load_moe), re-encoded
once to x8pc (fp8_dynamic.pc_weights) for the fused kernels; the control uses the checkpoint's block-scaled bytes.
Inputs: real-text routing proxies (bench_moe_fp8.text_proxy_rows, RMS-normalized token embeddings; computed once in
the parent), one [192, H] block per chained layer.

1. Self-tests on every rank, before any timing (every metric is the max over ranks; a kernel that fails is not timed,
   and the job exits non-zero after the timing of the rest). The expert kernel's own tolerance (moe_fp8x8.x8_self_test,
   j165): against the host emulation (moe_decode_fused.routed_emulation, gu numerics) Frobenius rel < 1e-2 and every
   live row < 5e-2; against the fp32 reference on the checkpoint's own bytes (moe.routed_fp8_reference) rel < 0.08
   and every live row < 0.16; rows without a local expert exactly 0.
   router  the fused kernel ("gu") and round 1's ("r1") on 3 text blocks: top-10 ids bitwise equal (same order) to
           the XLA router on the device (moe_router_torch_topk_first: fp32 logits, top-10, softmax), routed sums as
           above.
   pad     padded decode rows (plan 49 found decode reading stale pool memory): text block 0 with its last 37 rows
           garbage (NaN, then 1e4) and valid = 0 on them: those output rows exactly 0 and their ids -1, every live
           row bitwise equal to the run with the padded rows zeroed, live ids equal to the XLA router's, live sums
           within the tolerance above. So a padded row cannot reach the reduce-scatter.
   routes  the routes-in entry ("gu") on j148's real routes, uniform routes and the synthetic tile routes the trip
           ablations time (every rank exactly n tiles), same tolerances.
   control the control layer's routed sum vs the fp32 reference, same reference tolerance.
   Routing stats per rank (active local experts, rows of the busiest expert) as a row.
2. Timing: chains of K = 1 / 17 layers per region, per layer = (t17 - t1) / 16. One layer, as the engine issues it
   (S = T / world rows per rank, 4 S per TP4 group):
       a = AR_tp4(h / 4); s = a[tp_rank S:(tp_rank + 1) S]; g = AG(X_j[rank S:(rank + 1) S] + 2^-100 s);
       y = moe(g); c = RS(y); h = AR_tp4(onehot(tp_rank) c)
   (2^-100 s keeps the chain's data dependency without changing the routed rows). moe:
       coll        y = g / world (the collectives alone)
       fused_gu    y = the round-2 kernel's routed sum
       r1_gu       y = round 1's kernel (the same-job control)
       ctl_xmajor  today's best real-expert path: XLA router, rows padded to 256 (cc4e91b5's pad_rows),
                   moe_xmajor_fp8.routed_xmajor_served (the expert-major b6q kernel on 32-row tiles), first 192 rows;
                   its kernel still drops pad stores with oob_mode.skip (plan 45, j198 / j200: such DMAs fault the
                   sequencer after enough earlier kernels in a process), so it runs, with its self-test, in its own
                   fresh process group after the fused kernels' (every fused DMA stays at oob_mode error)
       diagnostics (identity collectives; column 0 of y a live sink): route_only = phases 1-2 (router, scales, the
                   barrier, schedule, lists), route_p1 = phase 1 alone, null = one copy per program (the call's fixed
                   cost with the same operands); nozero = fused_gu without the partial's zero fill (wrong result)
       routes_*    the routes-in entry on given routes (identity collectives): "text" = the blocks' own top-10 (the
                   host router), so fused_gu_id - routes_gu_text_id is the router's cost; "t4" / "t28" = every rank
                   exactly 4 / 28 tiles of 32 rows (2 / 14 per program): the per-tile slope of the full trip ("gu"),
                   of its DMAs alone ("dma": weights, scales, lists, gathers, scatters; no compute) and of its compute
                   alone ("pe": the weights loaded once), against the DMA floor (13.2 us per tile, 26.4 per trip)
   "_id" points replace the four collectives by identities (AG = the full block, RS = the rank's rows, AR = no-op):
   the kernel (or control) alone.
Rows -> $VIBESYS_ARTIFACTS_DIR/p50_rows.jsonl, summary -> p50_summary.json (per layer us per point; fused_gu against
the round-2 lines: go <= 330, stretch <= 300 us per layer at EP32 with collectives).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common
from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import p0a, p0b

H = 2560
T_DEC = 192
TOP_K = 10
KS = (1, 17)
N_BLOCKS = max(KS)  # text blocks: one per chained layer
ROWS_FILE = "p50_rows.jsonl"
TINY = 2.0 ** -100
# the expert kernel's own tolerance (moe_fp8x8.x8_self_test, plan 35 / j165): Frobenius rel < TOL_EMU and every live
# row < 5 TOL_EMU vs the emulation, rel < TOL_REF and every live row < 2 TOL_REF vs the fp32 reference, rows without a
# local expert exactly 0
TOL_EMU, TOL_REF = 1e-2, 0.08
LINES_US = dict(go=330.0, stretch=300.0, r1=454.3)  # round 2 (EP32, with collectives); r1: j189's fused_gu
N_PAD = 37  # padded rows of the pad self-test
TILE_CASES = {"t4": 4, "t28": 28}  # synthetic routes: tiles per rank
DMA_FLOOR_TILE_US = 13.2  # the lead's per-tile weight-stream floor (26.4 us per two-tile trip)
# (name, moe kind, real collectives)
POINTS = {
    32: [("coll", "coll", True), ("fused_gu", "fused:gu", True), ("r1_gu", "r1", True),
         ("ctl_xmajor", "ctl_xmajor", True), ("fused_gu_id", "fused:gu", False), ("r1_gu_id", "r1", False),
         ("nozero_id", "fused:nozero", False), ("route_only_id", "fused:route_only", False),
         ("route_p1_id", "fused:route_p1", False), ("null_id", "fused:null", False),
         ("routes_gu_text_id", "routes:gu:text", False),
         ("routes_gu_t4_id", "routes:gu:t4", False), ("routes_gu_t28_id", "routes:gu:t28", False),
         ("routes_dma_t4_id", "routes:dma:t4", False), ("routes_dma_t28_id", "routes:dma:t28", False),
         ("routes_pe_t4_id", "routes:pe:t4", False), ("routes_pe_t28_id", "routes:pe:t28", False)],
    16: [("coll", "coll", True), ("fused_gu", "fused:gu", True), ("r1_gu", "r1", True),
         ("ctl_xmajor", "ctl_xmajor", True), ("fused_gu_id", "fused:gu", False),
         ("route_only_id", "fused:route_only", False)],
}


def tile_routes(n: int, es: int, EL: int, E: int, T: int, seed: int = 0):
    """Synthetic top-10 routes giving this rank exactly n tiles of 32 rows: tile i = local expert i % k on the 32-row
    block i // k (k = min(10, E_L) local experts per token at most), every other id outside [es, es + E_L).
    (weights [T, 10] fp32 softmax, ids [T, 10] int64)."""
    import torch

    g = torch.Generator().manual_seed(seed)
    k = min(TOP_K, EL)
    assert n <= k * (T // 32), (n, k, T)
    other = torch.tensor([e for e in range(E) if not es <= e < es + EL])
    ids = torch.empty(T, TOP_K, dtype=torch.int64)
    for t in range(T):
        b = t // 32
        nl_ = max(0, min(k, n - b * k))  # local experts of this token's block
        rest = other[torch.randperm(len(other), generator=g)[:TOP_K - nl_]]
        ids[t] = torch.cat([es + torch.arange(nl_), rest])
    return torch.softmax(torch.randn(T, TOP_K, generator=g), -1), ids


def pad_rows(x, topk_w, topk_ids, multiple: int = 128):
    """cc4e91b5's T pad (fix/qwen-moe-t192-pad): x, topk_w, topk_ids padded with zero rows / weight 0 / id -1 to a
    multiple of `multiple` rows (a pad row routes to no expert)."""
    import torch

    T = x.shape[0]
    n = -(-T // multiple) * multiple - T
    if n == 0:
        return x, topk_w, topk_ids
    return (torch.cat([x, x.new_zeros(n, x.shape[1])], 0), torch.cat([topk_w, topk_w.new_zeros(n, topk_w.shape[1])], 0),
            torch.cat([topk_ids, topk_ids.new_full((n, topk_ids.shape[1]), -1)], 0))


def x8_metrics(y, emu, ref) -> dict:
    """moe_fp8x8.x8_self_test's metrics of y [T, H] against the emulation and the fp32 reference (live rows: the
    reference row is nonzero), plus the max-abs ratio max|y - b| / max|b| (j186's first metric, informational)."""
    import torch

    y, emu, ref = y.float(), emu.float(), ref.float()
    live = ref.norm(dim=1) > 0
    r = dict(nonfinite=float(not bool(torch.isfinite(y).all())), dead_rows_nonzero=float((y[~live] != 0).sum()),
             live_rows=float(live.sum()))
    for nm, b in (("emu", emu), ("ref", ref)):
        r[f"rel_{nm}"] = float((y - b).norm() / b.norm().clamp_min(1e-30))
        rows = (y - b).norm(dim=1)[live] / b.norm(dim=1)[live]
        r[f"row_max_{nm}"] = float(rows.max()) if bool(live.any()) else 0.0
        r[f"maxabs_{nm}"] = float((y - b).abs().max() / b.abs().max().clamp_min(1e-30))
    r["emu_vs_ref"] = float((emu - ref).norm() / ref.norm().clamp_min(1e-30))
    return r


def x8_ok(m: dict) -> bool:
    return (m["nonfinite"] == 0 and m["dead_rows_nonzero"] == 0 and m["rel_emu"] < TOL_EMU
            and m["row_max_emu"] < 5 * TOL_EMU and m["rel_ref"] < TOL_REF and m["row_max_ref"] < 2 * TOL_REF)


def routing_stats(ids, es: int, EL: int) -> dict:
    """Active local experts and the busiest local expert's rows for top-k ids [T, k]."""
    import torch

    lid = ids - es
    loc = (lid >= 0) & (lid < EL)
    cnt = torch.zeros(EL, dtype=torch.int64)
    cnt.index_add_(0, lid[loc].flatten(), torch.ones(int(loc.sum()), dtype=torch.int64))
    return dict(active=int((cnt > 0).sum()), max_rows=int(cnt.max()), pairs=int(cnt.sum()))


def make_segment(moe, real: bool, ctx: dict):
    """The AG -> moe -> RS part of a layer: seg(xin [S, H], j, s, xf, ti, tw) -> c [S, H]. Identities when not real:
    AG = the full text block xf[j] (+ 2^-100 s on every rank's rows), RS = this rank's rows of y."""
    import torch.distributed._functional_collectives as fc

    world, S = ctx["world"], ctx["S"]

    def seg(xin, j, s, xf, ti, tw):
        g_all = fc.all_gather_tensor(xin, 0, ctx["wg"]) if real else xf[j] + s.repeat(world, 1) * TINY
        y = moe(g_all)
        return (fc.reduce_scatter_tensor(y, "sum", 0, ctx["wg"]) if real
                else y.view(world, S, -1).index_select(0, ctx["rank_t"])[0])

    return seg


def make_chain(K: int, seg, real: bool, ctx: dict):
    """K decode layers as one region: f(h [4 S, H], xp [K, S, H], xf [K, T, H], ti, tw) -> h. Per layer
    a = AR_tp4(h / 4); s = a's TP rank rows; c = seg(xp[j] + 2^-100 s, ...); h = AR_tp4(onehot(tp_rank) c)
    (no-ops when not real: a = h, h = c on every TP rank's rows)."""
    import torch.distributed._functional_collectives as fc

    tp, S = ctx["tp"], ctx["S"]

    def f(h, xp, xf, ti, tw):
        for j in range(K):
            a = fc.all_reduce(h * 0.25, "sum", ctx["tpg"]) if real else h
            s = a.view(tp, S, -1).index_select(0, ctx["tp_t"])[0]
            c = seg(xp[j] + s * TINY, j, s, xf, ti, tw)
            pp = (ctx["onehot"].view(tp, 1, 1) * c.unsqueeze(0)).reshape(tp * S, -1)
            h = fc.all_reduce(pp, "sum", ctx["tpg"]) if real else c.repeat(tp, 1)
        return h

    return f


# ------------------------------------------------------------------------------------------- rank side
def rank_main(rank: int, world: int, pack: dict) -> None:
    beat = common.Beat(pack["hb"], rank)
    torch, dist, rt, wg, dev = p0a._setup_rank(rank, "p50")

    from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import load_moe
    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import a2a as A
    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import glue as G
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_xmajor_fp8 as XM

    label = pack["label"]
    B = p0a.Bench(rank, world, beat, pack["out"], pack["iters"], pack["repeats"], pack["warm"], label,
                  pack["cores"])
    T = pack["T"]
    S = T // world
    tp = 4
    tpg = p0b.tp_groups(world, tp, rank)
    tp_rank = rank % tp
    beat(f"{label} load weights (layer {pack['layer']})")
    host = load_moe(pack["model_dir"], pack["layer"], rank, world=world, ep=world)
    es, EL = int(host["expert_start"]), host["w_gu"].shape[0]
    op = MF.fused_operands(host)
    wpc = MF.pc_from_operands(op)
    dop = {k: v.to(dev) for k, v in op.items()}
    wdev = {k: host[k].to(dev) for k in ("w_gu", "w_gu_s", "w_down", "w_down_s")}
    gate = host["gate"].to(torch.bfloat16)
    gate_dev = gate.to(dev)
    X = torch.load(pack["x_path"])  # [N_BLOCKS, T, H] bf16
    failures = []

    # ---- 1. self-tests (every comparison agreed across ranks; a failing variant is not timed, the job exits non-zero)
    bad = set()  # failed fused variants / "control"

    def check(tag, key, fn, crit, **extra):
        """fn() -> dict of local float metrics (no collectives inside, so a rank that raises cannot desynchronize
        the group); the max over ranks of every metric (inf where a rank raised) decides crit(metrics)."""
        err = None
        try:
            r = fn()
        except Exception as e:  # noqa: BLE001 - recorded in the row
            r, err = {}, f"{type(e).__name__}: {str(e)[:600]}"
        keys = sorted(r) if r else []
        names = [None] * world
        dist.all_gather_object(names, keys)
        keys = max(names, key=len)  # every rank reduces the same metric vector
        vec = torch.tensor([float(r.get(k, float("inf"))) for k in keys] + [0.0 if err is None else 1.0],
                           dtype=torch.float64)
        dist.all_reduce(vec, op=dist.ReduceOp.MAX)
        m = dict(zip(keys, vec[:-1].tolist()))
        ok = bool(vec[-1] == 0) and bool(keys) and crit(m)
        B.row(name=f"selftest_{tag}", part="selftest", key=key, ok=ok, any_rank_raised=bool(vec[-1] > 0),
              rank0_error=err, **m, **extra)
        if not ok:
            failures.append(f"{tag} {key}: {m} {err or ''}")
        return ok

    # the control kernel (j165's expert-major kernel) still drops pad stores with oob_mode.skip, which plan 45 found
    # faults the sequencer after enough earlier kernels in a process (j198 / j200): it runs in its own fresh process
    # group ("ctl", after the kernels' group), so the fused kernels (every DMA at oob_mode error) never share a
    # process with it
    ctl_part = pack.get("part") == "ctl"
    f_router = rt.compile(lambda x: M.moe_router_torch_topk_first(x, gate_dev)[:2])
    valid_dev = MF.valid_rows(T).to(dev)
    f_fused = f_routes = f_pad = None
    if not ctl_part:
        beat(f"{label} self-test: router + fused kernels")
        f_fused = {"gu": rt.compile(lambda x: MF.run_fused(x, dop, "gu", valid_dev)),
                   "r1": rt.compile(lambda x: MF.run_r1(x, dop))}
        for blk in range(3):
            xb = X[blk].contiguous()
            tw_x, ids_x = (t.cpu() for t in f_router(xb.to(dev)))
            ref = M.routed_fp8_reference(xb, tw_x, ids_x, host, es)
            emu = MF.routed_emulation(xb, tw_x, ids_x, wpc, es, "gu").bfloat16()
            for v in f_fused:
                def one(v=v):
                    y, ids_k = (t.cpu() for t in f_fused[v](xb.to(dev)))
                    ids_k = ids_k.long()
                    sets_differ = (ids_k.sort(1).values != ids_x.long().sort(1).values).any(1)
                    return dict(rows_ids_differ=int((ids_k != ids_x.long()).any(1).sum()),
                                rows_id_sets_differ=int(sets_differ.sum()), **x8_metrics(y, emu, ref))

                if v not in bad and not check("router", f"{v} block {blk}", one,
                                              lambda m: m["rows_ids_differ"] == 0 and x8_ok(m)):
                    bad.add(v)
        beat(f"{label} self-test: padded rows")
        f_pad = rt.compile(lambda x, vd: MF.run_fused(x, dop, "gu", vd))

        def one_pad():
            n = T - N_PAD
            xb = X[0].contiguous()
            xg = xb.clone()
            xg[n:] = float("nan")
            xg[n + N_PAD // 2:] = 1e4
            x0 = xb.clone()
            x0[n:] = 0
            vd = MF.valid_rows(T, n).to(dev)
            y, ids_k = (t.cpu() for t in f_pad(xg.to(dev), vd))
            y0, ids0 = (t.cpu() for t in f_pad(x0.to(dev), vd))
            tw_x, ids_x = (t.cpu() for t in f_router(x0.to(dev)))
            ref = M.routed_fp8_reference(xb[:n], tw_x[:n], ids_x[:n], host, es)
            emu = MF.routed_emulation(xb[:n], tw_x[:n], ids_x[:n], wpc, es, "gu").bfloat16()
            return dict(pad_rows_nonzero=float((y[n:] != 0).sum()), pad_ids_not_neg1=float((ids_k[n:] != -1).sum()),
                        live_differs_from_zero_pad=float((y[:n].view(torch.int16) != y0[:n].view(torch.int16)).sum()),
                        live_rows_ids_differ=int((ids_k[:n].long() != ids_x[:n].long()).any(1).sum()),
                        **x8_metrics(y[:n], emu, ref))

        if not check("pad", f"gu last {N_PAD} rows padded", one_pad,
                     lambda m: m["pad_rows_nonzero"] == 0 and m["pad_ids_not_neg1"] == 0 and
                     m["live_differs_from_zero_pad"] == 0 and m["live_rows_ids_differ"] == 0 and x8_ok(m)):
            bad.add("gu")
        beat(f"{label} self-test: routes-in kernels")
        rows_real = A.real_rows()
        f_routes = rt.compile(lambda x, tw, ti: MF.run_routes(x, tw, ti, dop, "gu", valid_dev))
        g = torch.Generator().manual_seed(5150)
        cases = {"j148_real": (None, A.draw_routes("real", T, 2, seed=5050, rows=rows_real)[1]),
                 "uniform": (None, torch.stack([torch.randperm(G.E, generator=g)[:TOP_K] for _ in range(T)]))}
        for case, n_t in TILE_CASES.items():
            cases[case] = tile_routes(n_t, es, EL, G.E, T, seed=60 + n_t)
        for case, (tw, ti) in cases.items():
            tw = A.gate_weights(ti, seed=51) if tw is None else tw
            xb = X[3].contiguous()
            ref = M.routed_fp8_reference(xb, tw, ti, host, es)

            def one(tw=tw, ti=ti, xb=xb, ref=ref):
                y, ids_k = (t.cpu() for t in f_routes(xb.to(dev), tw.to(dev), ti.to(dev)))
                emu = MF.routed_emulation(xb, tw, ti, wpc, es, "gu").bfloat16()
                return dict(ids_echo_bad=float(not torch.equal(ids_k.long(), ti.long())), **x8_metrics(y, emu, ref))

            if not check("routes", f"gu {case}", one, lambda m: m["ids_echo_bad"] == 0 and x8_ok(m),
                         rank0_stats=routing_stats(ti, es, EL)):
                bad.add("routes")
    if ctl_part:
        beat(f"{label} self-test: control")

    def ctl_moe(g_all):
        tw_, ids_, _ = M.moe_router_torch_topk_first(g_all, gate_dev)
        xp, twp, idp = pad_rows(g_all, tw_, ids_)
        return XM.routed_xmajor_served(xp, twp, idp, wdev, es)[:g_all.shape[0]]

    def one_ctl():
        f_ctl = rt.compile(ctl_moe)
        xb = X[0].contiguous()
        tw_x, ids_x = (t.cpu() for t in f_router(xb.to(dev)))
        y, ref = f_ctl(xb.to(dev)).cpu().float(), M.routed_fp8_reference(xb, tw_x, ids_x, host, es)
        live = ref.norm(dim=1) > 0
        return dict(rel_ref=float((y - ref).norm() / ref.norm().clamp_min(1e-30)),
                    row_max_ref=float(((y - ref).norm(dim=1)[live] / ref.norm(dim=1)[live]).max()),
                    maxabs_ref=MF.rel_err(y, ref))

    if ctl_part and not check("control", "ctl_xmajor", one_ctl,
                              lambda m: m["rel_ref"] < TOL_REF and m["row_max_ref"] < 2 * TOL_REF):
        bad.add("ctl_xmajor")
    if not ctl_part:  # the timed blocks' routing (host fp32 router, the device's top-10 up to summation order)
        stats = [routing_stats(M.moe_router_torch_topk_first(X[j], gate)[1], es, EL) for j in range(N_BLOCKS)]
        st = [None] * world
        dist.all_gather_object(st, stats)
        B.row(name="routing_stats", part="selftest", layer=pack["layer"], blocks=N_BLOCKS, per_rank=st,
              max_rows=max(s["max_rows"] for r in st for s in r), max_active=max(s["active"] for r in st for s in r),
              mean_active=sum(s["active"] for r in st for s in r) / (world * N_BLOCKS),
              mean_max_rank_active=sum(max(r[j]["active"] for r in st) for j in range(N_BLOCKS)) / N_BLOCKS)
    if failures:
        B.row(name="selftest_failures", part="selftest", failures=failures, not_timed=sorted(bad))
    f_fused = f_routes = f_router = f_pad = None  # drop the self-test executables before timing
    gc.collect()

    # ---- 2. timing
    rank_t = torch.tensor([rank], dtype=torch.int64).to(dev)
    tp_t = torch.tensor([tp_rank], dtype=torch.int64).to(dev)
    onehot = torch.nn.functional.one_hot(torch.tensor(tp_rank), tp).to(torch.bfloat16).to(dev)
    xs_part = X[:, rank * S:(rank + 1) * S].contiguous().to(dev)  # [N_BLOCKS, S, H]
    xs_full = X.contiguous().to(dev)  # [N_BLOCKS, T, H]
    route_args = {"text": [M.moe_router_torch_topk_first(X[j], gate)[:2] for j in range(N_BLOCKS)]}
    for case, n_t in TILE_CASES.items():
        route_args[case] = [tile_routes(n_t, es, EL, G.E, T, seed=60 + n_t + j) for j in range(N_BLOCKS)]
    route_dev = {c: (torch.stack([ti for _, ti in v]).to(torch.int32).to(dev),
                     torch.stack([tw for tw, _ in v]).float().to(dev)) for c, v in route_args.items()}
    h0 = X[0, :tp * S].contiguous().to(dev)
    none_ti, none_tw = route_dev["text"]

    ctx = dict(world=world, S=S, tp=tp, wg=wg, tpg=tpg, tp_t=tp_t, rank_t=rank_t, onehot=onehot)

    def segment(kind, real):
        parts_ = kind.split(":")
        if kind == "coll":
            moe = lambda g_all: g_all * (1.0 / world)  # noqa: E731
            return make_segment(moe, real, ctx)
        if kind == "r1":
            return make_segment(lambda g_all: MF.run_r1(g_all, dop)[0], real, ctx)
        if kind == "ctl_xmajor":
            return make_segment(ctl_moe, real, ctx)
        if parts_[0] == "fused" and parts_[1] in MF.K.DIAG:  # only column 0 of y is written (the live sink)
            moe = lambda g_all, v=parts_[1]: g_all * 0.0 + MF.run_fused(g_all, dop, v, valid_dev)[0][:, :1]  # noqa
            return make_segment(moe, real, ctx)
        if parts_[0] == "fused":
            return make_segment(lambda g_all, v=parts_[1]: MF.run_fused(g_all, dop, v, valid_dev)[0], real, ctx)
        if parts_[0] == "routes":  # the routes of layer j from the chain's ti / tw operands
            assert not real
            v = parts_[1]

            def seg(xin, j, s, xf, ti, tw):
                g_all = xf[j] + s.repeat(world, 1) * TINY
                y = MF.run_routes(g_all, tw[j], ti[j], dop, v, valid_dev)[0]
                return y.view(world, S, -1).index_select(0, ctx["rank_t"])[0]

            return seg
        raise ValueError(kind)

    for name, kind, real in POINTS[world]:
        if (kind == "ctl_xmajor") != ctl_part:
            continue
        gate_key = {"fused:gu": "gu", "fused:nozero": "gu", "r1": "r1", "ctl_xmajor": "ctl_xmajor"}.get(
            kind, "routes" if kind.startswith("routes:") else None)
        if gate_key in bad:
            B.row(name=name, part="time", kind=kind, error="not timed: its self-test failed")
            continue
        seg = segment(kind, real)
        ti, tw = route_dev[kind.split(":")[2]] if kind.startswith("routes:") else (none_ti, none_tw)
        fns = {k: rt.compile(make_chain(k, seg, real, ctx)) for k in KS}
        B.run(name, fns, (h0, xs_part, xs_full, ti, tw), part="time", kind=kind, collectives=real, T=T, EL=EL,
              layer=pack["layer"])
        del fns
        gc.collect()
    if failures:
        raise RuntimeError(f"self-test failed (not timed: {sorted(bad)}): {failures}")


# ------------------------------------------------------------------------------------------- summary
def _per_layer_us(r) -> float | None:
    t = r.get("t_ms") or {}
    if str(KS[0]) not in t or str(KS[-1]) not in t:
        return None
    return (t[str(KS[-1])] - t[str(KS[0])]) / (KS[-1] - KS[0]) * 1000.0


def summarize(out_dir: Path) -> dict:
    rows = [json.loads(line) for line in (out_dir / ROWS_FILE).read_text().splitlines() if line.strip()] \
        if (out_dir / ROWS_FILE).exists() else []
    S = dict(lines_us=LINES_US, worlds={})
    for r in rows:
        w = S["worlds"].setdefault(str(r.get("world")), dict(points={}, selftest=[], errors=[]))
        if r.get("part") == "selftest":
            w["selftest"].append({k: v for k, v in r.items() if k not in ("per_rank", "cores", "time", "group")})
        if "error" in r:
            w["errors"].append(dict(name=r.get("name"), error=r["error"]))
        if r.get("part") == "time" and "t_ms" in r:
            w["points"][r["name"]] = dict(per_layer_us=_per_layer_us(r), t_ms=r["t_ms"], kind=r.get("kind"),
                                          collectives=r.get("collectives"))
    for wk, w in S["worlds"].items():
        p = {k: v["per_layer_us"] for k, v in w["points"].items()}
        w["selftest_ok"] = bool(w["selftest"]) and all(s.get("ok", True) for s in w["selftest"])
        d = {}
        if p.get("fused_gu") is not None:
            us = p["fused_gu"]
            w["fused_gu"] = dict(per_layer_us=us, verdict="stretch" if us <= LINES_US["stretch"] else
                                 "go" if us <= LINES_US["go"] else "miss", minus_r1_j189_us=us - LINES_US["r1"])

        def diff(nm, a_, b_, scale=1.0):
            if p.get(a_) is not None and p.get(b_) is not None:
                d[nm] = (p[a_] - p[b_]) * scale

        diff("fused_minus_coll_us", "fused_gu", "coll")
        diff("fused_minus_r1_us", "fused_gu", "r1_gu")
        diff("fused_minus_ctl_xmajor_us", "fused_gu", "ctl_xmajor")
        diff("r1_minus_coll_us", "r1_gu", "coll")
        diff("ctl_xmajor_minus_coll_us", "ctl_xmajor", "coll")
        diff("fused_id_minus_r1_id_us", "fused_gu_id", "r1_gu_id")
        diff("router_us", "fused_gu_id", "routes_gu_text_id")  # the in-kernel router (phase 1's extra work)
        diff("zero_fill_us", "fused_gu_id", "nozero_id")  # the partial's zero fill, if not hidden
        diff("route_minus_null_us", "route_only_id", "null_id")
        diff("p1_minus_null_us", "route_p1_id", "null_id")
        diff("tiles_us", "fused_gu_id", "route_only_id")  # tiles, their pipeline fill and phase 4
        # per program tile: the t28 - t4 slope over (28 - 4) / 2 = 12 tiles per program
        n_slope = (TILE_CASES["t28"] - TILE_CASES["t4"]) / 2
        for m in ("gu", "dma", "pe"):
            diff(f"tile_{m}_us", f"routes_{m}_t28_id", f"routes_{m}_t4_id", 1.0 / n_slope)
        if "tile_gu_us" in d:
            d["trip_gu_us"] = 2 * d["tile_gu_us"]
            d["dma_floor_tile_us"] = DMA_FLOOR_TILE_US
            if "tile_dma_us" in d and "tile_pe_us" in d:
                d["tile_bound"] = "pe" if d["tile_pe_us"] >= d["tile_dma_us"] else "dma"
        w["derived"] = d
    return S


def print_summary(S: dict) -> None:
    for wk, w in sorted(S["worlds"].items()):
        print(f"== EP{wk}: self-test ok {w.get('selftest_ok')}", flush=True)
        for k, v in w["points"].items():
            us = v["per_layer_us"]
            print(f"   {k:16s} {us:8.1f} us/layer" if us is not None else f"   {k:16s}  n/a", flush=True)
        for k in ("fused_gu", "derived"):
            if k in w:
                print(f"   {k}: {w[k]}", flush=True)
        for e in w["errors"]:
            print(f"   ERROR {e}", flush=True)
    print("P50_SUMMARY " + json.dumps(S, default=str)[:6000], flush=True)


# ------------------------------------------------------------------------------------------- driver
def _group(cores, label, out, a, extra) -> int:
    hb = Path(common.fresh_tmp(f"hb_{label}_"))
    pack = dict(hb=str(hb), out=str(out / ROWS_FILE), iters=a.iters, repeats=a.repeats, warm=a.warm, label=label,
                cores=cores, T=T_DEC, **extra)
    t = time.time()
    print(f"PROGRESS group {label} cores={cores}", flush=True)
    rc = common.spawn_watched(rank_main, cores, pack, hb, a.stall, label)
    print(f"[{label}] rc={rc} after {time.time() - t:.0f} s", flush=True)
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worlds", default="32,16")
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--model-dir", default=os.environ.get("QWEN_MODEL_DIR", "/model"))
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--stall", type=float, default=1500.0)
    ap.add_argument("--summarize", default=None, help="only summarize the rows in this directory")
    a = ap.parse_args()
    if a.summarize:
        print_summary(summarize(Path(a.summarize)))
        return 0
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import text_proxy_rows

    out = common.out_dir()
    worlds = [int(w) for w in a.worlds.split(",") if w]
    cores = common.job_cores(max(worlds))
    print(json.dumps(dict(probe="p50", cores=cores, chips=common.chip_layout(cores), args=vars(a),
                          env=common.env_meta())), flush=True)
    x_path = Path(common.fresh_tmp("p50_x_")) / "x.pt"
    torch.save(text_proxy_rows(a.model_dir, N_BLOCKS * T_DEC).view(N_BLOCKS, T_DEC, H).contiguous(), x_path)
    rc_all = 0
    for w in worlds:  # the fused kernels' group, then the control's in a fresh process group (see rank_main)
        for part in ("kernels", "ctl"):
            rc = _group(cores[:w], f"p50_ep{w}" + ("_ctl" if part == "ctl" else ""), out, a,
                        dict(x_path=str(x_path), model_dir=a.model_dir, layer=a.layer, part=part))
            rc_all = rc_all or rc
    S = summarize(out)
    (out / "p50_summary.json").write_text(json.dumps(S, indent=1, default=str))
    print_summary(S)
    print(f"P50_EXIT {rc_all}", flush=True)
    return rc_all


if __name__ == "__main__":
    common.main_guard(main)
