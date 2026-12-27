"""Does the decode expert kernel get faster on fewer token rows? One NeuronCore, no collectives.

    python -m merlin.serving.ergo.neuron.bench.moe_rows_bench --out DIR       # device job, 1 core
    python -m merlin.serving.ergo.neuron.bench.moe_rows_bench --compile-only  # neuronx-cc on every arm, no device
    python -m merlin.serving.ergo.neuron.bench.moe_rows_bench --cpu           # NKI simulator, small hidden size

C32's batched verify gathers 128 token rows (4 groups x 32) and runs `moe_ep_decode` on all of them, although a rank
needs only the rows routed to its four experts. At 64 rows or fewer the kernel can run two K blocks side by side on
TensorE (`ctile` 2). Weights: the served packed E4M1 experts of rank `--rank`, MoE layers 1-3, chained in one region.

Routing: every rank waits for the slowest one at the reduction, so the bench routes like the BUSIEST rank, not like the
mean one. In recorded decode routing (27 sequences x 4 tokens per step) the mean rank gets 13 rows and the busiest rank
of a layer 50-56 (median 49-55), on all 4 of its experts, with 40-47 rows on its busiest expert: 50 rows, 55 routes here.

ARMS (T gathered rows, RC route rows)
  t128, t128b   as served: T 128, RC 512, no column tiling (A/A: their distance is the noise)
  t64           T 64, RC 256, ctile 2. RC 256 holds any routing of 64 rows (4 local experts), so only rows can overflow
  t64_r128      T 64, RC 128, ctile 2
  t64_ct1       T 64, RC 128, no column tiling: what the tiling itself gives
  t32, t32_ct4  T 32, RC 128, ctile 2 / 4 (27 rows; information only)
  t128_0, t64_0 the same graphs with no route: the fixed cost of a call, and of an overflow call that has nothing to do
  full128       work tables + kernel as served; full64: row selection + tables + kernel + scatter back to 128 rows
The verdict needs t128 and t64 (and their "_0" graphs, which are the same); any other arm that fails is only skipped.
CHECKS, before any timing: every arm against exact fp32 math on the unpacked weights (worst row below REF_REL), rows
without a local route exactly 0, and a PLANTED FAULT (one route left out of the reference) that the check must see.

LINES, written before any device data (ms per kernel call, median over rounds of the paired differences)
  void   |t128 - t128b| > AA_MAX, or the saving is within that noise of the line: repeat on a quiet host.
  stop   t128 - t64 < LINE (7.6 ms per step of 63 MoE layers).
  pass   otherwise. `full128 - full64` is then the saving a served layer can get when no rank overflows; the DECISION
         also prices the step with the share of layers on which some rank has more than 64 rows (OVERFLOW).
Limits: one core has the chip's HBM to itself; served, four cores share it. A "_0" arm includes a third of one launch.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

LINE, AA_MAX, REF_REL = 0.12, 0.03, 5e-3
T, VALID, E_L, MOE_LAYERS = 128, 108, 4, 63
LAYERS = (1, 2, 3)
# Share of layers on which some rank has more than 64 rows: recorded decode ids / prefill marginals. The rows past 64
# (mean 6-9, at most 36) then go into a second pass; taken from the rows that only the rank's busiest expert serves, that
# pass read one expert in every recorded case. Two passes of 64 hold any routing of 128 rows.
OVERFLOW = (0.13, 0.25)
BUSY = ((0, 40), (38, 46), (45, 49), (47, 50))  # per local expert: the span of the rank's routed rows it takes
SMALL = ((0, 22), (20, 24), (23, 26), (25, 27))
ARMS = {  # name: (rows, RC, ctile, routing)
    "t128": (128, 512, 1, BUSY), "t64": (64, 256, 2, BUSY), "t64_r128": (64, 128, 2, BUSY),
    "t64_ct1": (64, 128, 1, BUSY), "t32": (32, 128, 2, SMALL), "t32_ct4": (32, 128, 4, SMALL),
    "t128_0": (128, 512, 1, ()), "t64_0": (64, 256, 2, ())}
FULL = ("full128", "full64")
OPTIONAL = ("t64_r128", "t64_ct1", "t32", "t32_ct4", *FULL)


# ------------------------------------------------------------------------------------------------ pure parts
def routing(spans, local, seed: int = 0, En: int = 256):
    """(ids [T, 8], weights [T, 8]) of a step with VALID real rows (the others masked: ids -1, weight 0); the rows of
    `spans` are routed to the local experts, everything else goes to other ranks' experts."""
    import torch
    g = torch.Generator().manual_seed(seed)
    others = torch.tensor([e for e in range(En) if e not in local])
    ids = torch.stack([others[torch.randperm(len(others), generator=g)[:8]] for _ in range(T)])
    w = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
    rows = torch.randperm(T, generator=g)
    ids[rows[VALID:]], w[rows[VALID:]] = -1, 0.0
    for k, (a, b) in enumerate(spans):
        ids[rows[a:b], k] = local[k]
    return ids.to(torch.int32), w


def select_rows(ids, w, local, J: int):
    """The rows with a route to `local`, in order, packed into J slots: (sel [J] row per slot (0 when empty), ids [J, 8]
    (-1 when empty), w [J, 8], back [T] slot per row (J: none)). Compares, sums and matmuls of small integers in fp32, so
    it compiles in a Neuron region. The caller must know that at most J rows have a local route."""
    import torch
    f = torch.float32
    n = ids.shape[0]
    m = (ids.unsqueeze(-1) == local.view(1, 1, -1).to(ids.dtype)).to(f).sum((1, 2)).clamp_max(1.0)
    pos = torch.cumsum(m, 0) - m
    oh = (pos.view(1, n) == torch.arange(J, dtype=f, device=ids.device).view(J, 1)).to(f) * m.view(1, n)
    occ = oh.sum(1, keepdim=True)
    sel = (oh * torch.arange(n, dtype=f, device=ids.device).view(1, n)).sum(1)
    back = m * pos + (1.0 - m) * J
    return sel.to(torch.int64), (oh @ ids.to(f) - (1.0 - occ)).to(torch.int32), oh @ w, back.to(torch.int64)


def reference(x, ids, w, local, C, skip=None):
    """This rank's routed partial [rows, H] in fp32 on the CPU, with the kernel's BF16 rounding points. `C`: canonical
    weights. skip = (row, expert slot): leave that route out (the planted fault)."""
    import torch
    out = torch.zeros(x.shape[0], x.shape[1])
    for s, e in enumerate(local):
        t, k = torch.nonzero(ids == e, as_tuple=True)
        keep = torch.tensor([(int(r), s) != skip for r in t], dtype=torch.bool)
        t, k = t[keep], k[keep]
        if not len(t):
            continue
        h = (torch.relu(x[t].float() @ C["up"][s]) ** 2).to(torch.bfloat16).float()
        y = ((h * C["s2"][s]).to(torch.bfloat16).float() @ C["down"][s]) * C["ds"][s]
        o = (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-12) * C["nw"][s]).to(torch.bfloat16).float()
        out.index_add_(0, t, o * w[t, k].unsqueeze(1))
    return out


def worst_row(got, ref) -> float:
    """Largest relative error of a routed row; inf when a row without a route is not exactly 0 or a value is not
    finite."""
    n = ref.norm(dim=1)
    on = n > 0
    if not bool(got.isfinite().all()) or bool((got[~on] != 0).any()):
        return float("inf")
    return float(((got - ref).norm(dim=1)[on] / n[on]).max()) if bool(on.any()) else 0.0


def decide(ms: dict) -> dict:
    """ms: arm -> ms per call, one value per round -> the verdict and the numbers behind it (module docstring)."""
    def d(a, b):
        return statistics.median(x - y for x, y in zip(ms[a], ms[b]))
    med = {a: statistics.median(v) for a, v in ms.items()}
    noise, save = abs(d("t128", "t128b")), d("t128", "t64")
    r = dict(verdict="PASS", noise_ms=noise, save_ms=save, line_ms=LINE,
             per_expert_ms=dict(t128=(med["t128"] - med["t128_0"]) / E_L, t64=(med["t64"] - med["t64_0"]) / E_L),
             fixed_ms=dict(t128=med["t128_0"], t64=med["t64_0"]))
    if "t64_r128" in ms:
        r["save_r128_ms"] = d("t128", "t64_r128")
        if "t64_ct1" in ms:
            r["tiling_ms"] = d("t64_ct1", "t64_r128")
    if noise > AA_MAX or abs(save - LINE) <= noise:
        r["verdict"] = "VOID"
    elif save < LINE:
        r["verdict"] = "STOP"
    if all(a in ms for a in FULL):
        net = r["net_save_ms"] = d("full128", "full64")
        over = net - r["per_expert_ms"]["t64"]  # an overflowing layer reads one expert twice (OVERFLOW)
        r["step_save_ms"] = {str(p): dict(overflow_in_kernel=MOE_LAYERS * ((1 - p) * net + p * over),
                                          overflow_second_call=MOE_LAYERS * ((1 - p) * net + p * over - med["t64_0"]))
                             for p in OVERFLOW}
    return r


# --------------------------------------------------------------------------------------------- weights, regions
def canonical(L) -> dict:
    """fp32 views of a kernel-layout layer (packed E4M1), for `reference`."""
    import torch

    from merlin.serving.ergo.neuron.ops import moe_e4m1 as E4
    from merlin.serving.ergo.neuron.ops import moe_layout as ML
    H, s2t = L["ds"].shape[1], L["up_s2t"]
    f8 = [E4.unpack_rows(L[k]).view(torch.float8_e4m3fn) for k in ("up", "down")]
    return dict(up=ML.up_canonical(f8[0], H).float(), down=ML.down_canonical(f8[1], H, True).float(), ds=L["ds"],
                nw=L["nw"], s2=s2t.view(s2t.shape[0], 2, 128, -1).transpose(2, 3).reshape(s2t.shape[0], -1))


def real_layers(shards: str, rank: int) -> list:
    """The served kernel-layout MoE weights of `rank`, layers LAYERS (built as `NeuronOps` builds them)."""
    import torch

    from merlin.serving.ergo.neuron.engine.layout import PRESETS
    from merlin.serving.ergo.neuron.engine.weights import rank_weights
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    _, sw, _ = rank_weights(f"shards:{shards}:{max(LAYERS) + 1}", PRESETS["v1cpsg8-c32-e4m1"], rank)
    out = []
    for i in LAYERS:
        ex = range(sw.e0, sw.e0 + sw.e_per)
        us, ds = (torch.stack(t) for t in zip(*(sw.expert_scales(i, e) for e in ex)))
        nm = sw.norms(i)
        L = MD.ep_layer_weights(None, us, None, ds, nm["expert_norm"][list(ex)].float(),
                                sw.full(f"layers.{i}.gate").to(torch.bfloat16), nm["router_bias"].float(),
                                list(range(sw.e_per)), e4m1_packed=sw.expert_e4m1(i))
        out.append({k: L[k] for k in ("up", "up_s2t", "down", "ds", "nw")} | dict(local=torch.tensor(list(ex))))
    return out


def synthetic_layers(H: int) -> list:
    import torch

    from merlin.serving.ergo.neuron.ops import moe_e4m1 as E4
    from merlin.serving.ergo.neuron.ops import moe_layout as ML
    g, out, I = torch.Generator().manual_seed(7), [], 4096

    def p2(n, lo, hi):
        return torch.exp2(torch.randint(lo, hi + 1, (E_L, n), generator=g).float())
    for _ in LAYERS:
        def w8(*s):
            v = torch.tensor([0., 1., 2., 3., 4., 6.])[torch.randint(0, 6, s, generator=g)] * 32
            return (v * (torch.randint(0, 2, s, generator=g) * 2 - 1)).to(torch.float8_e4m3fn)
        ds = p2(H, -12, -8)
        ka = ML.kernel_args(w8(E_L, H, I), p2(I, -14, -10), w8(E_L, I, H), ds, qblocked=True)
        out.append(dict(up=E4.e4m1_weight(ka["up"]), up_s2t=ka["up_s2t"], down=E4.e4m1_weight(ka["down"]), ds=ds,
                        nw=1 + 0.1 * torch.randn(E_L, H, generator=g), local=torch.tensor([0, 1, 2, 3])))
    return out


def kernel(x, L, tb, ctile: int):
    """`moe_decode_ep`'s one-pass call of the served kernel, with `ctile` as given."""
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    kw = dict(up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4, e4m1=2, x_pad=False)
    if ctile > 1:
        kw["ctile"] = ctile
    return MD.consume_scratch(MD._kern("ep_decode")[2](
        x, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], tb["item_e"], tb["item_src"], tb["item_dst_tok"],
        tb["n_iter"], tb["row_tok"], tb["row_w"], tb["row_slot"], allrows=True, scratch_out=False, **kw))


def arm_fn(ctile: int):
    return lambda xs, Ls, tbs: tuple(kernel(x, L, tb, ctile) for x, L, tb in zip(xs, Ls, tbs))


def full_fn(name: str):
    import torch

    from merlin.serving.ergo.neuron.ops import moe

    def as_served(xs, Ls, ids, w):
        return tuple(kernel(x, L, moe.ep_tables_dev(i, v, L["local"].to(torch.int32), RC=512), 1)
                     for x, L, i, v in zip(xs, Ls, ids, w))

    def selected(xs, Ls, ids, w):
        outs = []
        for x, L, i, v in zip(xs, Ls, ids, w):
            loc = L["local"].to(torch.int32)
            sel, i_, v_, back = select_rows(i, v, loc, 64)
            y = kernel(x.index_select(0, sel), L, moe.ep_tables_dev(i_, v_, loc, RC=256), 2)
            outs.append(torch.cat([y, y.new_zeros(1, y.shape[1])]).index_select(0, back))
        return tuple(outs)
    return as_served if name == "full128" else selected


def cases(Ls) -> dict:
    """arm -> (region, its CPU inputs, [per layer: rows, ids, weights the reference needs])."""
    import torch

    from merlin.serving.ergo.neuron.ops import moe
    H, g = Ls[0]["ds"].shape[1], torch.Generator().manual_seed(11)
    xs = [torch.randn(T, H, generator=g).to(torch.bfloat16) for _ in Ls]
    out, fns = {}, {}
    for name, (J, RC, ct, spans) in ARMS.items():
        xj, tbs, ref = [], [], []
        for k, (x, L) in enumerate(zip(xs, Ls)):
            loc = L["local"].to(torch.int32)
            ids, w = routing(spans, L["local"].tolist(), seed=k)
            if J < T:
                sel, ids, w, _ = select_rows(ids, w, loc, J)
                x = x[sel].contiguous()
            xj.append(x)
            tbs.append(moe.ep_tables_dev(ids, w, loc, RC=RC))
            ref.append((x, ids, w))
        out[name] = (fns.setdefault((J, RC, ct), arm_fn(ct)), (xj, Ls, tbs), ref)
    rt = [routing(BUSY, L["local"].tolist(), seed=k) for k, L in enumerate(Ls)]
    for name in FULL:
        out[name] = (full_fn(name), (xs, Ls, [i for i, _ in rt], [w for _, w in rt]),
                     [(x, i, w) for x, (i, w) in zip(xs, rt)])
    return out


def to(tree, dev, memo):
    import torch
    if isinstance(tree, torch.Tensor):
        if id(tree) not in memo:
            memo[id(tree)] = (tree.contiguous().to(dev), tree)
        return memo[id(tree)][0]
    if isinstance(tree, dict):
        return {k: to(v, dev, memo) for k, v in tree.items()}
    return [to(v, dev, memo) for v in tree]


# ------------------------------------------------------------------------------------------------------ runs
def check(name, outs, ref, Ls, Cs) -> dict:
    """Every layer of one arm against fp32 math; the reference without one of the arm's routes must fail."""
    import torch
    errs, caught = [], True
    for k, (y, (x, ids, w), L, C) in enumerate(zip(outs, ref, Ls, Cs)):
        y, loc = y.float(), L["local"].tolist()
        errs.append(worst_row(y, reference(x, ids, w, loc, C)))
        r = torch.nonzero(ids == loc[1])
        if k == 0 and len(r):
            caught = worst_row(y, reference(x, ids, w, loc, C, skip=(int(r[0, 0]), 1))) > REF_REL
    return dict(kind="check", arm=name, worst_row=errs, fault_caught=caught, ok=max(errs) < REF_REL and caught)


def run(args, beat) -> dict:
    """Checks (all modes but --compile-only) and timings (device only)."""
    import torch
    res: dict = dict(rows=[], failed=[], skipped=[])
    beat("weights")
    Ls = synthetic_layers(2048) if args.cpu else real_layers(args.shards, args.rank)
    Cs = None if args.compile_only else [canonical(L) for L in Ls]
    cs, memo, fns, ready = cases(Ls), {}, {}, {}
    if args.arms:
        cs = {k: v for k, v in cs.items() if k in args.arms.split(",")}
    if not args.cpu:
        from merlin.serving.ergo.neuron import runtime as rt
        from merlin.serving.ergo.neuron.ops import moe_device as MD
        MD.build_kernels()
    for name, (fn, inp, ref) in cs.items():
        beat(f"{name}: compile" + ("" if args.compile_only else " + check"))
        t0 = time.time()
        try:
            if args.cpu:
                f, a = fn, inp
            else:
                if id(fn) not in fns:
                    fns[id(fn)] = rt.compile(fn)
                f, a = fns[id(fn)], to(inp, "neuron:0", memo)
            if args.compile_only:
                from libtorch_neuronx_lite.compile.native_backend import native_precompile
                with native_precompile():
                    f(*a)
                r = dict(kind="compile", arm=name, ok=True)
            else:
                r = check(name, [y.cpu() for y in f(*a)], ref, Ls, Cs)
        except Exception as e:  # noqa: BLE001 - report every arm
            r = dict(kind="error", arm=name, ok=False, error=f"{type(e).__name__}: {e}"[-800:])
        r["s"] = round(time.time() - t0, 1)
        res["rows"].append(r)
        print("ROW " + json.dumps(r), flush=True)
        if r["ok"]:
            ready[name] = (f, a)
        else:
            res["skipped" if name in OPTIONAL else "failed"].append(name)
    if args.cpu or args.compile_only or res["failed"]:
        return res
    ready["t128b"] = ready["t128"]
    order, ms = list(ready), {a: [] for a in ready}

    def block(name, n):
        f, a = ready[name]
        rt.wait(f(*a))
        t = time.perf_counter()
        for i in range(n):
            y = f(*a)
            if i % 8 == 7:
                rt.wait(y)
        rt.wait(y)
        return (time.perf_counter() - t) * 1e3 / n / len(LAYERS)
    for a in order:
        block(a, 16)
    gc.disable()
    for r in range(args.rounds):  # every round visits the arms forwards and backwards, starting one arm later
        o = order[r % len(order):] + order[:r % len(order)]
        v: dict = {a: [] for a in order}
        for a in o + o[::-1]:
            v[a].append(block(a, args.iters))
        for a in order:
            ms[a].append(sum(v[a]) / 2)
        beat(f"round {r + 1} of {args.rounds}")
    gc.enable()
    for a in order:
        q = sorted(ms[a])
        res["rows"].append(dict(kind="time", arm=a, ms_per_call=statistics.median(q), lo=q[0], hi=q[-1], rounds=ms[a]))
        print("ROW " + json.dumps({k: v for k, v in res["rows"][-1].items() if k != "rounds"}), flush=True)
    res["decision"] = decide(ms)
    return res


def main(argv=None) -> int:
    import resource
    ap = argparse.ArgumentParser(description="Decode expert kernel at 128 against 64 gathered rows (module docstring)")
    ap.add_argument("--shards", default="/scratch/models/ergo/shards-v1-c32-e4m1-exact")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument("--iters", type=int, default=48)
    ap.add_argument("--arms", default="", help="only these arms (no timing decision; for --cpu / --compile-only)")
    ap.add_argument("--stall-s", type=float, default=900, help="exit when nothing progresses for this long")
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/moe_rows_bench"))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--compile-only", action="store_true")
    args = ap.parse_args(argv)
    if args.arms and not (args.cpu or args.compile_only):
        ap.error("--arms needs --cpu or --compile-only")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NEURON_CC_FLAGS", "")  # the toolchain removes an unset one while other threads spawn
    os.environ["ERGO_MOE_DECODE_1PASS"] = "1"
    if args.cpu:
        os.environ.update(NEURON_PLATFORM_TARGET_OVERRIDE="trn2", NEURON_LIBTORCH_CPU_MODE="1", NKI_SIMULATOR="1")
    elif args.compile_only:
        os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    else:
        vis = [c for c in os.environ.get("NEURON_RT_VISIBLE_CORES", "").split(",") if c.strip()]
        if vis:
            os.environ["NEURON_RT_VISIBLE_CORES"] = vis[0]
        os.environ["NEURON_RT_NUM_CORES"] = "1"
        os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", "127.0.0.1:63443")
        os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "120")
    os.chdir(tempfile.mkdtemp(prefix="moerows_"))  # neuronx-cc writes its logs into the working directory
    t0, state = time.time(), dict(at="start", t=time.time())

    def beat(at):
        state.update(at=at, t=time.time())
        print(f"[{time.time() - t0:7.1f}s] {at}", flush=True)

    def watch():
        while True:
            time.sleep(5)
            if time.time() - state["t"] > args.stall_s:
                print(f"STALL: no progress for {args.stall_s} s at {state['at']}", flush=True)
                os._exit(3)
    threading.Thread(target=watch, daemon=True).start()
    import torch
    with torch.no_grad():
        if args.compile_only:
            from libtorch_neuronx_lite.compile.lite_compile_only import lite_compile_only
            with lite_compile_only():
                res = run(args, beat)
        else:
            res = run(args, beat)
    (out / "moe_rows_bench.json").write_text(json.dumps(res, indent=1))
    if res["failed"]:
        print(f"VERDICT FAIL: arms {res['failed']} (see their ROW lines)", flush=True)
        return 4
    if "decision" in res:
        d = res["decision"]
        print("DECISION " + json.dumps(d), flush=True)
        print(f"VERDICT {d['verdict']}: 64 tiled rows save {d['save_ms']:.3f} ms per call (line {LINE}, noise "
              f"{d['noise_ms']:.3f}), {d.get('net_save_ms', float('nan')):.3f} with row selection and scatter", flush=True)
    else:
        print(f"OK (skipped: {res['skipped']})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
