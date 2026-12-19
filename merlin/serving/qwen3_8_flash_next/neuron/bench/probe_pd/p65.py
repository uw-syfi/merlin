"""Plan 65 (stage 1): the one-launch decode MoE v2 (ops/moe_decode_fused_v2_nki.py) against plan 50's frozen round-1
kernel (r1, the engine's PD_DECODE_8C MoE today) on ONE chip, with the padded B10 glue alone; no collectives.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd.p65 --parts r1glue,v2
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd.p65 --summarize <dir with p65_rows.jsonl>

Four ranks, one per LNC2 logical core of the job's first chip (p0a / p50's harness: gloo world for CPU barriers and
the self-test agreement only, NRT system profile on rank 0 only, no NTFF, no DGE notifications, neuronx-cc cwd in a
fresh temp dir, heartbeat watchdog, rt.wait after every execution). Rank r holds EP32 rank EP_RANKS[r]'s 16 experts
of --layer (bench_moe_fp8.load_moe, x8pc as fused_operands; v2 re-lays the same bytes, moe_decode_fused.v2_operands).
Inputs: real-text routing proxies (bench_moe_fp8.text_proxy_rows), N_BLOCKS blocks of T_MAX rows; a point at T uses
each block's first T rows. Two process groups, each self-tests before it times (a kernel whose self-test fails is not
timed, and the job exits non-zero):

r1glue  self-tests: r1 at T 256 / 192 / 96 / 64 on 2 text blocks (top-10 ids bitwise the XLA router's on the device,
        p50's x8 tolerance against the gu emulation and the fp32 reference); the glue chain (device vs the same
        function on the CPU, rel < GLUE_TOL) at B8 (24 rows per group, T 192) and B10 (30 -> 32, T 256).
        timing: r1_T{64,96,192,256}; glue_T{192,256} = the padded glue alone (program.py world_gather_rows with the
        zero-row cat at B10 + this TP rank's slice, decode_pd.fill_padded, world_scatter_rows' slice and [:n], the
        all-gather / reduce-scatter replaced by shape-keeping identities, the MoE by y = g / 32); r1glue_T{192,256} =
        that glue around r1 (the served block minus the collectives).
v2      rank 0 holds two weight sets: "a" = EP32 rank 0 (typical: no overflow trip on the proxy's routes) and "h" =
        EP32 rank 7 (HOT_RANKS: the proxy's hottest at layer 1, parity unions of 155 / 236 rows at T 256 / 384, so 1
        overflow trip); ranks 1-3 use their own set for both. self-tests (largest T first): set a at T 384 / 288 /
        256 / 192 / 128 / 96 / 64 on 2 text blocks, set h at T 384 / 288 / 256 / 192 (ntu 1) and 384 (ntu 2) on
        block 0: ids bitwise the XLA router's, x8 tolerance, the debug entry's per-program row counts and overflow
        trips equal on both programs and to the host model (moe_decode_fused.v2_overflow_trips), its y bitwise the
        served entry's; batch composition at T 384 / 192: live rows bitwise equal when shifted by T/3 rows behind
        other rows, when the last 37 rows hold garbage (3e4 x randn) and when they hold copies of row 0
        (fill_padded's form); concentrated routing (every token on local experts es and es + 1: 2 / 1 overflow
        trips at T 384 / 256) on the routes-in entry: tolerance, trips, and rows bitwise equal under a roll of 165
        rows (rows move between the main pass and the overflow trips); the 4-launch region form of every timed
        (set, ntu, T) (qualnames i0..i3 in one NEFF, j231 / j235): each launch's y and ids bitwise the single
        launch's on the same rows.
        timing: v2_T{64,96,128,192,256,288,384} (set a), v2hot_T{192,256,288,384} (set h), v2n2hot_T384 (set h,
        ntu 2: a static second token tile instead of the overflow trip), v2rt_{text,hot}_T384 (routes-in instances
        q0..q3, set a: the router's cost and the overflow trip's), v2glue_T256 (the B10 glue around v2, set a).
A point is a chain of K = 1 / 4 launches in one region (4 = a region's MoE layers, the served form): launch j runs on
x_j = X_j + 2^-100 y_{j-1} (the chain's data dependency; x_j is X_j bitwise). Per K the median of --iters executions
(rank 0's nc_exec_running union); per launch = t4 / 4 (served form, the frozen predictions' number) and the slope
(t4 - t1) / 3. Rows -> $VIBESYS_ARTIFACTS_DIR/p65_rows.jsonl, summary -> p65_summary.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common
from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import p0a, p50

H = 2560
E = 512
TOP_K = 10
EP = 32
EP_RANKS = (0, 9, 18, 27)  # the EP32 rank whose experts job rank r holds ("typical": no overflow trip on the proxy)
# rank 0's second set: EP32 rank 7, the proxy's hottest at layer 1 (host router on text_proxy_rows, blocks 0-3: its
# parity unions reach 155 rows at T 256 and 236 at T 384, so 1 overflow trip; the other ranks time their own set)
HOT_RANKS = (7, 9, 18, 27)
T_HOTSET = (384, 288, 256, 192)
T_N2 = (384,)  # ntu 2 (256 list entries per expert pass) on the hot set
T_R1 = (256, 192, 96, 64)  # self-test order: largest first
T_V2 = (384, 288, 256, 192, 128, 96, 64)
V2_CASES = [("a", 1, T) for T in T_V2] + [("h", 1, T) for T in T_HOTSET] + [("h", 2, T) for T in T_N2]
T_MAX = 384
T_COMP = (384, 192)  # batch-composition self-tests
T_HOT = (384, 256)  # concentrated-routing self-tests (2 / 1 overflow trips)
ROLL = 165
N_GARB = 37
GLUE_N = {192: 24, 256: 30}  # world-gathered rows T -> verify rows per DP group (B8: 8 x 3, B10: 10 x 3 -> 32)
DP, TP = 8, 4
KS = (1, 4)
N_BLOCKS = 6  # 4 chained + 2 for the composition tests
TINY = 2.0 ** -100
GLUE_TOL = 1e-3
ROWS_FILE = "p65_rows.jsonl"
# frozen before the job (plan 65 + stage 0's perf-sim): per launch t4 / 4, rank 0, us
PRED = dict(v2_192=(200.0, 250.0), v2_384_over_192=1.15, r1_192=(260.0, 340.0), r1_kernel_cause_ratio=3.0,
            glue_delta_us=50.0, b10_excess_us=(1000.0, 1450.0))
KILL = dict(v2_192_us=330.0, v2_384_over_192=1.3)


# ------------------------------------------------------------------------------------------- host helpers
def hot_routes(T: int, es: int, seed: int = 0):
    """Concentrated routes: every token on local experts es (parity 0) and es + 1 (parity 1) plus 8 others outside
    them -> n_0 = n_1 = T rows, ceil(T / 128) - 1 overflow trips on both programs. (weights [T, 10] fp32, ids int64)"""
    import torch

    g = torch.Generator().manual_seed(seed)
    others = torch.tensor([e for e in range(E) if e not in (es, es + 1)])
    ids = torch.stack([torch.cat([torch.tensor([es, es + 1]), others[torch.randperm(len(others), generator=g)[:8]]])
                       for _ in range(T)])
    return torch.softmax(torch.randn(T, TOP_K, generator=g), -1), ids


def make_chain(K: int, layer, ret_all: bool = False):
    """K MoE launches as one region: f(xs [>= K, T, H], *extra) -> y of the last launch; launch j runs layer(x_j, j,
    *extra) -> (y, ids) on x_j = xs[j] + 2^-100 y_{j-1}. ret_all: (y_last, ys [K, T, H], ids [K, T, 10]) (the
    region self-test: every launch's output stays live)."""
    import torch

    def f(xs, *extra):
        h, ys, ids = None, [], []
        for j in range(K):
            x = xs[j] if h is None else xs[j] + h * TINY
            y, i = layer(x, j, *extra)
            h = y
            ys.append(y)
            ids.append(i)
        return (h, torch.stack(ys), torch.stack(ids)) if ret_all else h

    return f


def chain_inputs(xs, ys):
    """Host x_j of make_chain from its inputs and the launches' outputs (the same bf16 ops)."""
    return [xs[0]] + [xs[j] + ys[j - 1] * TINY for j in range(1, ys.shape[0])]


def glue_layer(moe, N: int):
    """One decode MoE world block as program.py / decode_pd run it at N verify rows per DP group, minus the
    collectives: layer(x [N, H], j, xf [T, H], live [T], tp_t [1], rank_t [1]) -> [N, H] (tp_t / rank_t: this rank's
    TP and EP32 rank, int64 step inputs as the engine's tp_rank). world_gather_rows (padded: + zero rows to a multiple
    of TP; this TP rank's slice by index_select; the world all-gather -> xf + 2^-100 the slice repeated on every
    rank's rows), fill_padded over the DP groups, moe(g, j), world_scatter_rows (the reduce-scatter -> this rank's
    slice of y by index_select, the TP all-gather -> the slice repeated TP times, padded: [:N])."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.engine.decode_pd import fill_padded
    from merlin.serving.qwen3_8_flash_next.neuron.engine.program import Layout

    lay = Layout(world=EP, tp=TP, split=True, pad=True)
    n2 = lay.slice_rows(N)
    s = n2 // TP
    T = DP * n2

    def layer(x, j, xf, live, tp_t, rank_t):
        if lay.padded(N):
            x = torch.cat([x, x.new_zeros(n2 - N, x.shape[1])], 0)
        part = x.reshape(TP, s, -1).index_select(0, tp_t)[0]
        g = fill_padded(xf + part.repeat(T // s, 1) * TINY, live, DP)
        y = moe(g, j)
        r = y.view(T // s, s, -1).index_select(0, rank_t)[0]
        full = r.repeat(TP, 1)
        return full[:N] if lay.padded(N) else full

    return layer, T


def glue_live(N: int):
    """moe_live of the glue's world block: every DP group's N rows live (B10: the 2 pad rows of 32 are 0.0)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.program import Layout, moe_live_rows

    return moe_live_rows(Layout(world=EP, tp=TP, split=True, pad=True), [N] * DP, N)


def make_glue_chain(K: int, layer):
    """f(xp [>= K, N, H], xf [>= K, T, H], live, tp_t, rank_t) -> [N, H]: K glue blocks, block j on
    xp[j] + 2^-100 h_{j-1}."""
    def f(xp, xf, live, tp_t, rank_t):
        h = None
        for j in range(K):
            x = xp[j] if h is None else xp[j] + h * TINY
            h = layer(x, j, xf[j], live, tp_t, rank_t)
        return h

    return f


def rank_index(epr: int):
    """(tp_t, rank_t) int64 [1] of EP32 rank epr."""
    import torch

    return torch.tensor([epr % TP], dtype=torch.int64), torch.tensor([epr], dtype=torch.int64)


def bits_differ(a, b) -> float:
    import torch

    if a.shape != b.shape:
        return float("inf")
    if a.dtype == torch.bfloat16:
        return float((a.view(torch.int16) != b.view(torch.int16)).sum())
    return float((a != b).sum())


# ------------------------------------------------------------------------------------------- rank side
def rank_main(rank: int, world: int, pack: dict) -> None:
    beat = common.Beat(pack["hb"], rank)
    torch, dist, rt, wg, dev = p0a._setup_rank(rank, "p65")

    from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import load_moe
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF

    label, part = pack["label"], pack["part"]
    B = p0a.Bench(rank, world, beat, pack["out"], pack["iters"], pack["repeats"], pack["warm"], label,
                  pack["cores"])
    X = torch.load(pack["x_path"])  # [N_BLOCKS, T_MAX, H] bf16
    sets = {}  # "a": this rank's EP rank; "h": rank 0's hot EP rank (the others: their own, the same tensors)
    for nm, epr in (("a", EP_RANKS[rank]), ("h", HOT_RANKS[rank])):
        if nm == "h" and (part != "v2" or epr == EP_RANKS[rank]):
            sets["h"] = sets["a"]
            continue
        beat(f"{label} load weights (layer {pack['layer']}, EP32 rank {epr})")
        host = load_moe(pack["model_dir"], pack["layer"], epr, world=EP, ep=EP)
        op = MF.fused_operands(host)
        sets[nm] = dict(epr=epr, host=host, es=int(host["expert_start"]), EL=host["w_gu"].shape[0],
                        wpc=MF.pc_from_operands(op),
                        dop={k: v.to(dev) for k, v in (MF.v2_operands(op) if part == "v2" else op).items()})
    A = sets["a"]
    es, EL, epr = A["es"], A["EL"], A["epr"]
    gate = A["host"]["gate"].to(torch.bfloat16)  # the router: the same on every rank
    gate_dev = gate.to(dev)
    failures, bad = [], set()

    def check(tag, key, fn, crit, **extra):
        """p50's: fn() -> local float metrics (no collectives inside); the max over ranks (inf where a rank raised)
        decides crit(metrics)."""
        err = None
        try:
            r = fn()
        except Exception as e:  # noqa: BLE001 - recorded in the row
            r, err = {}, f"{type(e).__name__}: {str(e)[:600]}"
        names = [None] * world
        dist.all_gather_object(names, sorted(r) if r else [])
        keys = max(names, key=len)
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

    def cpu(out):
        return [t.cpu() for t in out]

    def router_fn():
        return rt.compile(lambda x: M.moe_router_torch_topk_first(x, gate_dev)[:2])

    def routed_checks(S, xb, tw, ti, y):
        ref = M.routed_fp8_reference(xb, tw, ti, S["host"], S["es"])
        emu = MF.routed_emulation(xb, tw, ti, S["wpc"], S["es"], "gu").bfloat16()
        return p50.x8_metrics(y, emu, ref)

    def dbg_metrics(S, ti, dbg, ntu):
        n, trips = MF.v2_overflow_trips(ti, S["es"], S["EL"], ntu=ntu)
        d = dbg.long()
        return dict(dbg_programs_differ=float(not torch.equal(d[0], d[1])),
                    dbg_vs_host=float(int(d[0, 0]) != n[0] or int(d[0, 1]) != n[1] or int(d[0, 3]) != trips),
                    trips=float(trips))

    def dbg_ok(m):
        return m["dbg_programs_differ"] == 0 and m["dbg_vs_host"] == 0

    idx_c = rank_index(epr)
    idx_d = tuple(t.to(dev) for t in idx_c)

    if part == "v2":  # routing per rank and set (host fp32 router): v2's per-program rows and trips per timed block
        stats = {}
        for nm in ("a", "h"):
            S = sets[nm]
            for T in T_V2:
                per = []
                for j in range(max(KS)):
                    ids = M.moe_router_torch_topk_first(X[j, :T], gate)[1]
                    n, trips = MF.v2_overflow_trips(ids, S["es"], S["EL"])
                    per.append(dict(n=n, trips=trips, trips_ntu2=MF.v2_overflow_trips(ids, S["es"], S["EL"], ntu=2)[1],
                                    **p50.routing_stats(ids, S["es"], S["EL"])))
                stats[f"{nm}{T}"] = per
        st = [None] * world
        dist.all_gather_object(st, dict(ep=(sets["a"]["epr"], sets["h"]["epr"]), per=stats))
        B.row(name="routing_stats", part="selftest", layer=pack["layer"], per_rank=st,
              max_trips={k: max(b["trips"] for r in st for b in r["per"][k]) for k in stats},
              rank0_trips={k: [b["trips"] for b in st[0]["per"][k]] for k in stats},
              rank0_n={k: [b["n"] for b in st[0]["per"][k]] for k in stats})

    # ---- 1. self-tests
    if part == "r1glue":
        dop = A["dop"]
        for T in T_R1:
            beat(f"{label} self-test r1 T={T}")
            f_router, f_r1 = router_fn(), rt.compile(lambda x: MF.run_r1(x, dop))
            for blk in (0, 1):
                def one(T=T, blk=blk, f_router=f_router, f_r1=f_r1):
                    xb = X[blk, :T].contiguous()
                    tw, ti = cpu(f_router(xb.to(dev)))
                    y, ids = cpu(f_r1(xb.to(dev)))
                    return dict(rows_ids_differ=float((ids.long() != ti.long()).any(1).sum()),
                                **routed_checks(A, xb, tw, ti, y))

                if "r1" not in bad and not check("r1_router", f"T {T} block {blk}", one,
                                                 lambda m: m["rows_ids_differ"] == 0 and p50.x8_ok(m)):
                    bad.add("r1")
        for T, N in GLUE_N.items():
            beat(f"{label} self-test glue T={T}")
            layer_c, _ = glue_layer(lambda g, j: g * (1.0 / EP), N)
            f_dev = rt.compile(make_glue_chain(max(KS), layer_c))
            live = glue_live(N)

            def one_glue(T=T, N=N, f_dev=f_dev, layer_c=layer_c, live=live):
                xp, xf = X[:, :N].contiguous(), X[:, :T].contiguous()
                yd = f_dev(xp.to(dev), xf.to(dev), live.to(dev), *idx_d).cpu().float()
                yc = make_glue_chain(max(KS), layer_c)(xp, xf, live, *idx_c).float()
                return dict(rel=float((yd - yc).norm() / yc.norm().clamp_min(1e-30)),
                            nonfinite=float(not bool(torch.isfinite(yd).all())), rows=float(yd.shape[0]))

            if not check("glue", f"T {T} N {N}", one_glue,
                         lambda m, N=N: m["rel"] < GLUE_TOL and m["nonfinite"] == 0 and m["rows"] == N):
                bad.add("glue")
    else:
        f_v2, routers = {}, {}  # (set, ntu, T) -> the single-launch region (instance i0); T -> the XLA router
        for nm, ntu, T in V2_CASES:
            S = sets[nm]
            beat(f"{label} self-test v2 router set {nm} ntu {ntu} T={T}")
            f_router = routers[T] = routers.get(T) or router_fn()
            f_v2[nm, ntu, T] = rt.compile(lambda x, d=S["dop"], u=ntu: MF.run_v2(x, d, "i0", ntu=u))
            f_dbg = rt.compile(lambda x, d=S["dop"], u=ntu: MF.run_v2_dbg(x, d, ntu=u))
            for blk in ((0, 1) if nm == "a" else (0,)):
                def one(S=S, ntu=ntu, T=T, blk=blk, f_router=f_router, f_v=f_v2[nm, ntu, T], f_dbg=f_dbg):
                    xb = X[blk, :T].contiguous()
                    tw, ti = cpu(f_router(xb.to(dev)))
                    y, ids = cpu(f_v(xb.to(dev)))
                    yd, idd, dbg = cpu(f_dbg(xb.to(dev)))
                    dm = dbg_metrics(S, ti, dbg, ntu)
                    if not dbg_ok(dm):  # diagnostics: every rank's per-program schedule against the host model
                        print(f"[rank {rank}] v2 dbg set {S['epr']} ntu {ntu} T {T} blk {blk}: device {dbg.tolist()} "
                              f"host {MF.v2_overflow_trips(ti, S['es'], S['EL'], ntu=ntu)}", flush=True)
                    local = ((ti.long() >= S["es"]) & (ti.long() < S["es"] + S["EL"])).any(1)
                    ya = y.float().abs()
                    return dict(rows_ids_differ=float((ids.long() != ti.long()).any(1).sum()),
                                dbg_y_bits=bits_differ(yd, y), dbg_ids_differ=float((idd != ids).sum()),
                                local_rows_zero=float(((ya.sum(1) == 0) & local).sum()),
                                rows_over_1e3=float((ya.amax(1) > 1e3).sum()),
                                **dm, **routed_checks(S, xb, tw, ti, y))

                if not check("v2_router", f"set {nm} ntu {ntu} T {T} block {blk}", one,
                             lambda m: (m["rows_ids_differ"] == 0 and m["dbg_y_bits"] == 0 and m["dbg_ids_differ"] == 0
                                        and dbg_ok(m) and p50.x8_ok(m)), ep=S["epr"]):
                    bad.add(f"v2:{nm}:{ntu}:{T}")
        for T in T_COMP:
            beat(f"{label} self-test v2 batch composition T={T}")

            def one_comp(T=T, f=f_v2["a", 1, T]):
                xa = X[0, :T].contiguous()
                ya, ia = cpu(f(xa.to(dev)))
                S_ = (T // 3) // 2 * 2
                xs_ = torch.cat([X[4, :S_], X[0, :T - S_]]).contiguous()
                ys_, is_ = cpu(f(xs_.to(dev)))
                n = T - N_GARB
                g = torch.Generator().manual_seed(65 + T)
                xg = xa.clone()
                xg[n:] = (torch.randn(N_GARB, H, generator=g) * 3e4).to(torch.bfloat16)
                yg, ig = cpu(f(xg.to(dev)))
                xc = xa.clone()
                xc[n:] = xa[0]
                yc, ic = cpu(f(xc.to(dev)))
                return dict(shift_bits=bits_differ(ys_[S_:], ya[:T - S_]), shift_ids=bits_differ(is_[S_:], ia[:T - S_]),
                            garbage_bits=bits_differ(yg[:n], ya[:n]), garbage_ids=bits_differ(ig[:n], ia[:n]),
                            copies_bits=bits_differ(yc[:n], ya[:n]), copies_ids=bits_differ(ic[:n], ia[:n]),
                            garbage_rows_nonfinite=float(not bool(torch.isfinite(yg[n:].float()).all())))

            if not check(
                    "v2_compose", f"T {T}", one_comp,
                    lambda m: all(m[k] == 0 for k in ("shift_bits", "shift_ids", "garbage_bits", "garbage_ids",
                                                      "copies_bits", "copies_ids"))):
                bad.add("v2")
        dop = A["dop"]
        f_rt = rt.compile(lambda x, tw, ti: MF.run_v2_routes(x, tw, ti, dop, "q0"))
        f_rtd = rt.compile(lambda x, tw, ti: MF.run_v2_dbg(x, dop, tw, ti))
        for T in T_HOT:
            beat(f"{label} self-test v2 concentrated routing T={T}")

            def one_hot(T=T):
                tw, ti = hot_routes(T, es, seed=T)
                xb = X[2, :T].contiguous()
                a = (xb.to(dev), tw.float().to(dev), ti.to(torch.int32).to(dev))
                y, ids = cpu(f_rt(*a))
                yd, _, dbg = cpu(f_rtd(*a))
                yr, _ = cpu(f_rt(xb.roll(ROLL, 0).to(dev), tw.roll(ROLL, 0).float().to(dev),
                                 ti.roll(ROLL, 0).to(torch.int32).to(dev)))
                return dict(ids_echo_bad=float(not torch.equal(ids.long(), ti.long())), dbg_y_bits=bits_differ(yd, y),
                            roll_bits=bits_differ(yr.roll(-ROLL, 0), y), **dbg_metrics(A, ti, dbg, 1),
                            **routed_checks(A, xb, tw, ti, y))

            if not check(
                    "v2_hot", f"T {T}", one_hot,
                    lambda m: (m["ids_echo_bad"] == 0 and m["dbg_y_bits"] == 0 and m["roll_bits"] == 0 and dbg_ok(m)
                               and p50.x8_ok(m))):
                bad.add("v2_routes")
        # the timed region form: 4 instances (i0..i3) in one NEFF, every timed (set, ntu, T)
        for nm, ntu, T in V2_CASES:
            beat(f"{label} self-test v2 region of {max(KS)} launches set {nm} ntu {ntu} T={T}")
            f_all = rt.compile(make_chain(max(KS), lambda x, j, d=sets[nm]["dop"], u=ntu:
                                          MF.run_v2(x, d, MF.V2_TAGS[j % 4], ntu=u), ret_all=True))

            def one_region(nm=nm, ntu=ntu, T=T, f_all=f_all):
                xs = X[:max(KS), :T].contiguous()
                _, ys, ids = cpu(f_all(xs.to(dev)))
                r = dict(y_bits=0.0, ids_differ=0.0)
                for j, xj in enumerate(chain_inputs(xs, ys)):
                    y1, i1 = cpu(f_v2[nm, ntu, T](xj.contiguous().to(dev)))
                    r["y_bits"] += bits_differ(ys[j], y1)
                    r["ids_differ"] += bits_differ(ids[j], i1)
                return r

            if not check("v2_region", f"set {nm} ntu {ntu} T {T} K {max(KS)}", one_region,
                         lambda m: m["y_bits"] == 0 and m["ids_differ"] == 0):
                bad.add(f"v2:{nm}:{ntu}:{T}")
    if failures:
        B.row(name="selftest_failures", part="selftest", failures=failures, not_timed=sorted(bad))
    gc.collect()

    # ---- 2. timing
    xs_dev = {T: X[:, :T].contiguous().to(dev) for T in sorted(set(T_V2) | set(T_R1) | set(GLUE_N))}

    def time_chain(name, kind, layer, args, **meta):
        fns = {k: rt.compile(make_chain(k, layer)) for k in KS}
        B.run(name, fns, args, part="time", kind=kind, layer=pack["layer"], EL=EL, **meta)
        del fns
        gc.collect()

    def time_glue(name, kind, moe, T):
        N = GLUE_N[T]
        layer_c, _ = glue_layer(moe, N)
        fns = {k: rt.compile(make_glue_chain(k, layer_c)) for k in KS}
        B.run(name, fns, (X[:, :N].contiguous().to(dev), xs_dev[T], glue_live(N).to(dev), *idx_d), part="time",
              kind=kind, T=T, N=N, layer=pack["layer"], EL=EL)
        del fns
        gc.collect()

    def skip(name, key):
        """A point is timed only if its own self-tests (and, for v2, the batch-composition ones) passed."""
        out = key in bad or (key.startswith("v2:") and "v2" in bad)
        if out:
            B.row(name=name, part="time", error="not timed: its self-test failed")
        return out

    if part == "r1glue":
        dop = A["dop"]
        for T in sorted(T_R1):
            if not skip(f"r1_T{T}", "r1"):
                time_chain(f"r1_T{T}", "r1", lambda x, j: MF.run_r1(x, dop), (xs_dev[T],), T=T)
        for T in sorted(GLUE_N):
            if not skip(f"glue_T{T}", "glue"):
                time_glue(f"glue_T{T}", "glue", lambda g, j: g * (1.0 / EP), T)
                if not skip(f"r1glue_T{T}", "r1"):
                    time_glue(f"r1glue_T{T}", "r1glue", lambda g, j: MF.run_r1(g, dop)[0], T)
    else:
        for nm, ntu, Ts, pre in (("a", 1, sorted(T_V2), "v2"), ("h", 1, sorted(T_HOTSET), "v2hot"),
                                 ("h", 2, sorted(T_N2), "v2n2hot")):
            for T in Ts:
                if not skip(f"{pre}_T{T}", f"v2:{nm}:{ntu}:{T}"):
                    time_chain(f"{pre}_T{T}", f"v2:{nm}:ntu{ntu}",
                               lambda x, j, d=sets[nm]["dop"], u=ntu: MF.run_v2(x, d, MF.V2_TAGS[j % 4], ntu=u),
                               (xs_dev[T],), T=T, ep_rank0=sets[nm]["epr"] if rank == 0 else None, ntu=ntu)
        dop = A["dop"]
        T = T_MAX
        for case in ("text", "hot"):
            if skip(f"v2rt_{case}_T{T}", "v2_routes"):
                continue
            r = [M.moe_router_torch_topk_first(X[j, :T], gate)[:2] if case == "text" else
                 hot_routes(T, es, seed=T + j) for j in range(max(KS))]
            ti = torch.stack([b[1] for b in r]).to(torch.int32).to(dev)
            tw = torch.stack([b[0] for b in r]).float().to(dev)
            time_chain(f"v2rt_{case}_T{T}", f"v2_routes:{case}",
                       lambda x, j, ti, tw: MF.run_v2_routes(x, tw[j], ti[j], dop, MF.V2_ROUTE_TAGS[j % 4]),
                       (xs_dev[T], ti, tw), T=T)
        if not skip("v2glue_T256", "v2:a:1:256"):
            time_glue("v2glue_T256", "v2glue", lambda g, j: MF.run_v2(g, dop, MF.V2_TAGS[j % 4])[0], 256)
    if failures:
        raise RuntimeError(f"self-test failed (not timed: {sorted(bad)}): {failures}")


# ------------------------------------------------------------------------------------------- summary
def per_launch(r) -> dict | None:
    t = r.get("t_ms") or {}
    k0, k1 = str(KS[0]), str(KS[-1])
    if k1 not in t:
        return None
    out = dict(per_launch_us=t[k1] / KS[-1] * 1000.0)
    if k0 in t:
        out["slope_us"] = (t[k1] - t[k0]) / (KS[-1] - KS[0]) * 1000.0
        out["t1_us"] = t[k0] * 1000.0
    return out


def summarize(out_dir: Path) -> dict:
    p = Path(out_dir) / ROWS_FILE
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []
    S = dict(pred=PRED, kill=KILL, points={}, selftest=[], errors=[], routing=None)
    for r in rows:
        if r.get("part") == "selftest":
            if r.get("name") == "routing_stats":
                S["routing"] = dict(max_trips=r.get("max_trips"), rank0_trips=r.get("rank0_trips"))
            else:
                S["selftest"].append({k: v for k, v in r.items() if k not in ("cores", "time", "group", "world",
                                                                             "chips")})
        if "error" in r:
            S["errors"].append(dict(name=r.get("name"), error=r["error"]))
        if r.get("part") == "time" and "t_ms" in r:
            pl = per_launch(r)
            if pl:
                S["points"][r["name"]] = dict(pl, kind=r.get("kind"), T=r.get("T"))
    S["selftest_ok"] = (bool(S["selftest"]) and all(s.get("ok", True) for s in S["selftest"])
                        and not any(s.get("name") == "selftest_failures" for s in S["selftest"]))
    us = {k: v["per_launch_us"] for k, v in S["points"].items()}
    d = {}

    def ratio(nm, a, b):
        if us.get(a) is not None and us.get(b):
            d[nm] = us[a] / us[b]

    def diff(nm, a, b, scale=1.0):
        if us.get(a) is not None and us.get(b) is not None:
            d[nm] = (us[a] - us[b]) * scale

    ratio("v2_384_over_192", "v2_T384", "v2_T192")
    ratio("v2_288_over_192", "v2_T288", "v2_T192")
    ratio("r1_256_over_192", "r1_T256", "r1_T192")
    ratio("r1_96_over_64", "r1_T96", "r1_T64")
    diff("r1_256_minus_192_us", "r1_T256", "r1_T192")
    diff("r1_96_minus_64_us", "r1_T96", "r1_T64")
    diff("glue_256_minus_192_us", "glue_T256", "glue_T192")
    diff("r1glue_256_minus_192_us", "r1glue_T256", "r1glue_T192")
    diff("v2_minus_r1_192_us", "v2_T192", "r1_T192")
    diff("v2_minus_r1_256_us", "v2_T256", "r1_T256")
    diff("v2_router_us_384", "v2_T384", "v2rt_text_T384")
    diff("v2_overflow_trip_us_384", "v2rt_hot_T384", "v2rt_text_T384", 0.5)  # hot: 2 trips, text (rank 0): 0
    diff("v2glue_minus_v2_256_us", "v2glue_T256", "v2_T256")
    # the proxy's hottest EP rank (rank 0's "h" set: 1 overflow trip at T >= 256 on its real routes)
    ratio("v2hot_384_over_v2_192", "v2hot_T384", "v2_T192")
    ratio("v2hot_384_over_v2hot_192", "v2hot_T384", "v2hot_T192")
    diff("v2hot_minus_v2_384_us", "v2hot_T384", "v2_T384")
    diff("v2hot_minus_v2_256_us", "v2hot_T256", "v2_T256")
    diff("v2n2hot_minus_v2hot_384_us", "v2n2hot_T384", "v2hot_T384")
    diff("v2hot_minus_r1_256_us", "v2hot_T256", "r1_T256")
    S["derived"] = d
    v = {}
    if "v2_T192" in us:
        lo, hi = PRED["v2_192"]
        v["v2_192_in_pred"] = lo <= us["v2_T192"] <= hi
        v["kill_v2_192"] = us["v2_T192"] > KILL["v2_192_us"]
    if "v2_384_over_192" in d:
        v["v2_flat_in_pred"] = d["v2_384_over_192"] <= PRED["v2_384_over_192"]
        v["kill_not_flat"] = d["v2_384_over_192"] > KILL["v2_384_over_192"]
    if v.get("kill_v2_192") is not None or v.get("kill_not_flat") is not None:
        v["killed"] = bool(v.get("kill_v2_192")) or bool(v.get("kill_not_flat"))
    if "r1_256_over_192" in d:
        v["b10_kernel_cause"] = d["r1_256_over_192"] >= PRED["r1_kernel_cause_ratio"]
    if "glue_256_minus_192_us" in d:
        v["b10_glue_alone_cause"] = d["glue_256_minus_192_us"] >= PRED["b10_excess_us"][0]
    S["verdict"] = v
    return S


def print_summary(S: dict) -> None:
    print(f"== p65: self-tests ok {S.get('selftest_ok')}", flush=True)
    for k, v in S["points"].items():
        print(f"   {k:20s} {v['per_launch_us']:8.1f} us/launch (t4/4)   slope {v.get('slope_us', float('nan')):8.1f}"
              f"   t1 {v.get('t1_us', float('nan')):8.1f}", flush=True)
    print(f"   derived: {json.dumps(S.get('derived'))}", flush=True)
    print(f"   verdict: {json.dumps(S.get('verdict'))}", flush=True)
    print(f"   routing: {json.dumps(S.get('routing'))}", flush=True)
    for e in S["errors"]:
        print(f"   ERROR {e}", flush=True)
    print("P65_SUMMARY " + json.dumps(S, default=str)[:8000], flush=True)


# ------------------------------------------------------------------------------------------- driver
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", default="r1glue,v2")
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--model-dir", default=os.environ.get("QWEN_MODEL_DIR", "/model"))
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--stall", type=float, default=900.0)
    ap.add_argument("--deadline", type=float, default=4200.0, help="seconds per process group")
    ap.add_argument("--exec-timeout", type=int, default=60)
    ap.add_argument("--summarize", default=None, help="only summarize the rows in this directory")
    a = ap.parse_args()
    if a.summarize:
        print_summary(summarize(Path(a.summarize)))
        return 0
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import text_proxy_rows

    os.environ["NEURON_RT_EXEC_TIMEOUT"] = str(a.exec_timeout)  # a hung launch errors instead of hanging
    out = common.out_dir()
    cores = common.job_cores(len(EP_RANKS))
    print(json.dumps(dict(probe="p65", cores=cores, chips=common.chip_layout(cores), args=vars(a),
                          env=common.env_meta())), flush=True)
    x_path = Path(common.fresh_tmp("p65_x_")) / "x.pt"
    torch.save(text_proxy_rows(a.model_dir, N_BLOCKS * T_MAX).view(N_BLOCKS, T_MAX, H).contiguous(), x_path)
    rc_all = 0
    for part in [p for p in a.parts.split(",") if p]:
        assert part in ("r1glue", "v2"), part
        hb = Path(common.fresh_tmp(f"hb_p65_{part}_"))
        pack = dict(hb=str(hb), out=str(out / ROWS_FILE), iters=a.iters, repeats=a.repeats, warm=a.warm,
                    label=f"p65_{part}", cores=cores, x_path=str(x_path), model_dir=a.model_dir, layer=a.layer,
                    part=part)
        t = time.time()
        print(f"PROGRESS group {part} cores={cores}", flush=True)
        rc = common.spawn_watched(rank_main, cores, pack, hb, a.stall, f"p65_{part}", deadline_s=a.deadline)
        print(f"[p65_{part}] rc={rc} after {time.time() - t:.0f} s", flush=True)
        rc_all = rc_all or rc
    S = summarize(out)
    (out / "p65_summary.json").write_text(json.dumps(S, indent=1, default=str))
    print_summary(S)
    print(f"P65_EXIT {rc_all}", flush=True)
    return rc_all


if __name__ == "__main__":
    common.main_guard(main)
