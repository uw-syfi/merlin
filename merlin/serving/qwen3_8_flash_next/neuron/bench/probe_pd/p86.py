"""Plan 86 (stage 1): the served-form v2g decode MoE launch (ops/moe_decode_v2g_nki.py) against the served block S0
(decode_pd.fused_moe_block: fill_padded + plan 65's v2r1 kernel + the torch shared expert + fp32 add / bf16 cast) on
ONE chip, no collectives.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd.p86
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd.p86 --summarize <dir with p86_rows.jsonl>

Four ranks, one per LNC2 logical core of the job's first chip (p65's harness: gloo world for CPU barriers and the
self-test agreement only, NRT system profile on rank 0 only, no NTFF, no DGE notifications, neuronx-cc cwd in a fresh
temp dir, heartbeat watchdog, rt.wait after every execution). Rank r holds EP32 rank EP_RANKS[r]'s 16 experts and
shared-expert slice of --layer (bench_moe_fp8.load_moe = weights.shard_moe_sliced; experts as fused_operands, the
engine's form); rank 0 also EP32 rank 7 ("h": the text proxy's hottest at layer 1, union 236 rows at T 384); ranks
1-3 use their own set for both. Inputs: real-text routing proxies (bench_moe_fp8.text_proxy_rows), N_BLOCKS blocks of
T_MAX rows; a point at T uses each block's first T rows; the decode batch has GROUPS = 8 DP groups (B16: T 384,
B8: T 192).

Self-tests (every rank, before any timing; the max over ranks decides; a failure is printed with both sides and the
job exits non-zero; a point whose self-test failed is not timed):
  fold   per set and T in T_SELF: a mixed batch (padded rows NaN, one group with no live row) through
         - s3f / s4f (fill only): y and ids bitwise v2r1's on fill_padded's rows (the routed math is v2's), ids
           bitwise the XLA router's, p50's x8 tolerance vs the gu emulation and the fp32 reference;
         - s3 / s4 (the served form): s4 bitwise s3, every row finite, no further from the block's fp32 reference
           than S0 (+ TOL_REF_EXCESS), within TOL_S0 of S0 (rel; rows < ROW_S0),
           a padded row's output bitwise its source row's;
         - s4_dbg: y bitwise s4's, its schedule row equal on both programs and to the host model (K3.schedule on
           the device router's ids);
         - repeats: s3 and s4 three more times on the same input, bitwise (a race shows as nondeterminism: j298);
  garbage (T 384, set a): random 3e4 garbage in the padded rows, bitwise the NaN-garbage outputs; no live row
         (T 192): s4f bitwise v2r1 on the zero rows, s4 finite;
  hot    (set a, T 384, given routes: j148's served routes of J148_SETS, the rank's experts mapped onto EP32 rank
         0's): s4rt bitwise s3rt and s3rt bitwise plan 65's v2_routes (the port's kernel), the schedule rows vs the
         host model (hot trips or the fallback loop), x8 tolerance, a roll of 165 rows bitwise (rows move between the
         main tile and the hot trips), five repeats of s4rt bitwise;
  region the timed form, 4 instances (i0..i3, distinct qualnames) in one NEFF, of s3 and s4 at T 384 (sets a and h)
         and s4 at T 192: each launch's y and ids bitwise the single launch's.
Timing (a chain of K = 1 / 4 launches in one region, launch j on x_j = X_j + 2^-100 y_{j-1}; per K the median of
--iters executions of rank 0; per launch = t4 / 4, the frozen predictions' number):
  T 384, sets a and h: S0 served block, S1 v2r1 alone, S2 v2 alone (v2 layout), S3 v2g fold only, S4 v2g fold + hot;
  T 192, set a: S0, S3, S4; ablations at T 384 set a: g2 (v2g's v2 copy), g2_dma (weights streamed, no compute),
  g2_pe (weights resident), S2 on rank 0 alone (ranks 1-3 idle);
  given routes at T 384, set a: s3rt / s4rt on the text router's routes (0 trips) and on J148_SETS (hot trips; the
  fallback loop for L15r17).
Rows -> $VIBESYS_ARTIFACTS_DIR/p86_rows.jsonl, summary (derived numbers and the frozen GO / KILL lines) ->
p86_summary.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common
from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import p0a, p50, p65

H = 2560
E = 512
TOP_K = 10
EP = 32
EL = E // EP
EP_RANKS = p65.EP_RANKS  # (0, 9, 18, 27)
HOT_RANKS = p65.HOT_RANKS  # (7, 9, 18, 27): rank 0's second set
GROUPS = 8  # DP groups of the decode batch (fill_padded's groups)
T_MAX = 384
T_SELF = (384, 192)  # self-test order: largest first
KS = (1, 4)
N_BLOCKS = 6
ROLL = 165
NREP = 3  # repeats of the served entries on the same input (fold); s4rt: 5
# s4 vs the device's S0 (j303: rel 2.5e-3 to 4.4e-3, rows <= 1.2e-2, no row bitwise): the kernel's shared slice rounds
# its GEMM outputs to bf16 as eager torch does (simulated with real layer-1 weights: 6e-6 from CPU S0), the device's
# XLA shared expert keeps fp32 intermediates (the kernel vs such an S0, simulated: 2.6e-3 / 3.6e-3). Both are as far
# from the fp32 block reference (3.2e-2 / 4.6e-2, the FP8 experts' error), which is the accuracy gate here
TOL_S0 = 6e-3
ROW_S0 = 2e-2
TOL_REF_EXCESS = 1e-3  # s4's rel to the fp32 reference minus S0's
ROWS_FILE = "p86_rows.jsonl"
TAGS = ("i0", "i1", "i2", "i3")  # in-region instances (layer mod 4)
# j148's served routes (bench/probe_pd/routes_j148_real_u16.bin.gz, physical ids: rank = id // 16, parity = id % 2):
# (layer, EP32 rank) programs that overflow at T 384 (the first 384 rows): L31 r30 both programs 2 trips (A 31 / 21);
# L43 r8 parity 1 2 trips (A 78); L15 r17 parity 0 n_A 271 > 128 (the fallback loop); L40 r12 parity 0 n_A 132
J148_SETS = {"L31r30": (31, 30), "L43r8": (43, 8), "L15r17": (15, 17), "L40r12": (40, 12)}
J148_TIMED = ("L31r30", "L15r17")
# frozen before the job (plan 86 + impl-73's j293 overflow read): us per launch, t4 / 4, rank 0
PRED = dict(S2_typ=(255.0, 290.0), S1_minus_S2=(0.0, 30.0), S0_typ=(400.0, 470.0), S0hot_minus_S0typ=(130.0, 160.0),
            S3_minus_S1_typ=(5.0, 30.0), S4_minus_S3_typ=(0.0, 20.0), S4hot_minus_S4typ=(25.0, 55.0),
            S4_192_le_S0_192_minus=40.0, hot_trip_us=(30.0, 55.0), full_trip_us=(140.0, 160.0))
GO = dict(S0hot_minus_S4hot=180.0, S0typ_minus_S4typ=80.0, S0_192_minus_S4_192=40.0, region_ms=0.6, kappa=0.75,
          hot_share=0.94)
KILL = dict(S0hot_minus_S4hot=120.0, S0typ_minus_S4typ=40.0)


# ------------------------------------------------------------------------------------------- host helpers
def j148_routes(layer: int, src_rank: int, T: int, es: int, seed: int = 0):
    """j148's served top-10 of `layer` (its first T rows; T <= 416), the ids of EP32 rank src_rank's experts moved
    onto [es, es + 16) by a bijective shift (id - 16 src_rank + es mod 512: the rows' local structure, other ranks'
    ids stay off the rank) -> (weights [T, 10] fp32: softmax of random logits, ids [T, 10] int64)."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import a2a

    ids = a2a.real_rows()[layer, :T]
    assert ids.shape[0] == T, (T, ids.shape)
    ids = (ids - EL * src_rank + es) % E
    return a2a.gate_weights(ids, seed + layer), ids


def mixed_live(T: int):
    """moe_live [T] fp32 of a mixed decode batch: per DP group a prefix of live rows (fill_padded's form: a group is
    live iff its first row is), one group with none."""
    import torch

    N = T // GROUPS
    pat = [N, N - 8, 0, N, 12, N, N - 1, 1]
    live = torch.zeros(T)
    for g, k in enumerate(pat):
        live[g * N:g * N + k] = 1.0
    return live


def with_garbage(x, live, kind: str = "nan", seed: int = 0):
    import torch

    x = x.clone()
    dead = live < 0.5
    if kind == "nan":
        x[dead] = float("nan")
    else:
        g = torch.Generator().manual_seed(seed)
        x[dead] = (torch.randn(int(dead.sum()), x.shape[1], generator=g) * 3e4).to(x.dtype)
    return x


def _make_kernels() -> dict:
    """Device launchers of every v2g variant the bench runs, one per in-region instance tag (qualname
    moe_dec_v2g_<variant>_<tag>_<source hash>); dbg variants: i0 only."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    except ImportError:  # CPU hosts: the host helpers still work
        return {}
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g_nki as K3

    h = K3.source_hash()
    out = {}
    for v in ("s3", "s4", "s3f", "s4f", "s3rt", "s4rt", "g2", "g2_dma", "g2_pe"):
        for t in TAGS:
            out[f"{v}@{t}"] = wrap_nki(nki.jit(K3.entry(v, f"{t}_{h}")))
    for v in ("s3_dbg", "s4_dbg", "s3rt_dbg", "s4rt_dbg"):
        out[f"{v}@i0"] = wrap_nki(nki.jit(K3.entry(v, f"i0_{h}")))
    return out


_KERNELS = _make_kernels()  # built at import time: defining an nki.jit kernel while dynamo traces fails


def launch(variant: str, tag: str, S: dict, x, fidx=None, routes=None):
    """Device launch of v2g `variant` instance `tag` on set S (its device operands): (y, ids[, dbg])."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g_nki as K3

    kw = K3.VARIANTS[variant]
    rt_ = kw.get("routes", False)
    a = K3.args(x, S["dop2"] if kw.get("wlay") == "v2" else S["dop"], fidx=fidx if kw.get("fill", True) else None,
                sh=S["dsh"] if kw.get("shared", True) and not rt_ else None,
                topk_w=routes[0] if rt_ else None, topk_ids=routes[1] if rt_ else None)
    return _KERNELS[f"{variant}@{tag}"][MF.NPROG](*a)


# ------------------------------------------------------------------------------------------- rank side
def rank_main(rank: int, world: int, pack: dict) -> None:
    beat = common.Beat(pack["hb"], rank)
    torch, dist, rt, wg, dev = p0a._setup_rank(rank, "p86")

    from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import load_moe
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g_nki as K3

    label = pack["label"]
    B = p0a.Bench(rank, world, beat, pack["out"], pack["iters"], pack["repeats"], pack["warm"], label,
                  pack["cores"])
    X = torch.load(pack["x_path"])  # [N_BLOCKS, T_MAX, H] bf16
    sets = {}
    for nm, epr in (("a", EP_RANKS[rank]), ("h", HOT_RANKS[rank])):
        if nm == "h" and epr == EP_RANKS[rank]:
            sets["h"] = sets["a"]
            continue
        beat(f"{label} load weights (layer {pack['layer']}, EP32 rank {epr})")
        host = load_moe(pack["model_dir"], pack["layer"], epr, world=EP, ep=EP)
        op = MF.fused_operands(host)
        sw = {k: host[k].to(torch.bfloat16) for k in ("sh_gate", "sh_up", "sh_down", "sh_gate_w")}
        sh = K3.shared_slice(sw["sh_gate"], sw["sh_up"], sw["sh_down"], sw["sh_gate_w"])
        dop = {k: v.to(dev) for k, v in op.items()}
        sets[nm] = dict(epr=epr, host=host, es=int(host["expert_start"]), EL=host["w_gu"].shape[0],
                        wpc=MF.pc_from_operands(op), dop=dop,
                        dop2={k: v.to(dev) for k, v in MF.v2_operands(op).items()},
                        dsh=tuple(t.to(dev) for t in sh),
                        wd={f"f_{k}": v for k, v in dop.items()} | {k: v.to(dev) for k, v in sw.items()})
    A = sets["a"]
    es = A["es"]
    gate = A["host"]["gate"].to(torch.bfloat16)  # the router: the same on every rank
    gate_dev = gate.to(dev)
    failures, bad = [], set()

    def check(tag, key, fn, crit, **extra):
        """p65's: fn() -> local float metrics (no collectives inside); the max over ranks (inf where a rank raised)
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
            print(f"[rank {rank}] SELFTEST FAIL {tag} {key}: local {r} err {err}", flush=True)
        return ok

    def cpu(out):
        return [t.cpu() for t in out]

    bits = p65.bits_differ

    def routed_checks(S, xb, tw, ti, y):
        ref = M.routed_fp8_reference(xb, tw, ti, S["host"], S["es"])
        emu = MF.routed_emulation(xb, tw, ti, S["wpc"], S["es"], "gu").bfloat16()
        return p50.x8_metrics(y, emu, ref)

    def rel(a, b):
        a, b = a.float(), b.float()
        on = b.norm(dim=1) > 0
        rows = (a - b).norm(dim=1)[on] / b.norm(dim=1)[on]
        return float((a - b).norm() / b.norm().clamp_min(1e-30)), float(rows.max()) if bool(on.any()) else 0.0

    def block_reference(S, xf, tw, ti):
        """The block's fp32 reference on the filled rows: the routed fp32 reference on the checkpoint's own bytes plus
        the rank's shared-expert slice in fp32 (bf16 weights, fp32 everywhere)."""
        import torch.nn.functional as F

        g = {k: S["host"][k].float() for k in ("sh_gate", "sh_up", "sh_down", "sh_gate_w")}
        x32 = xf.float()
        sh32 = (F.silu(x32 @ g["sh_gate"]) * (x32 @ g["sh_up"])) @ g["sh_down"]
        sh32 = torch.sigmoid(x32 @ g["sh_gate_w"].t()) * sh32
        return M.routed_fp8_reference(xf, tw, ti, S["host"], S["es"]).float() + sh32

    f_router = rt.compile(lambda x: M.moe_router_torch_topk_first(x, gate_dev)[:2])
    host_x = {T: X[:, :T].contiguous() for T in T_SELF}

    # routing per set: the host schedule of every timed block (rank 0's sets: the hot trips / fallback expected)
    stats = {}
    for nm in ("a", "h"):
        S = sets[nm]
        for T in T_SELF:
            stats[f"{nm}{T}"] = [K3.schedule(M.moe_router_torch_topk_first(X[j, :T], gate)[1], S["es"], S["EL"])["dbg"]
                                 for j in range(max(KS))]
    for nm_, (L, r) in J148_SETS.items():
        stats[f"j148_{nm_}"] = K3.schedule(j148_routes(L, r, T_MAX, es)[1], es, EL)["dbg"]
    st = [None] * world
    dist.all_gather_object(st, dict(ep=(sets["a"]["epr"], sets["h"]["epr"]), sched=stats))
    B.row(name="routing_stats", part="selftest", layer=pack["layer"], per_rank=st,
          rank0=st[0]["sched"])

    # ---- 1. self-tests
    f = {}  # (variant, set, T) -> single-launch region (instance i0)

    def single(variant, nm, T, extra="fidx"):
        k = (variant, nm, T)
        if k not in f:
            S = sets[nm]
            if extra == "fidx":
                f[k] = rt.compile(lambda x, fidx, v=variant, S=S: launch(v, "i0", S, x, fidx=fidx))
            else:
                f[k] = rt.compile(lambda x, tw, ti, v=variant, S=S: launch(v, "i0", S, x, routes=(tw, ti)))
        return f[k]

    f_r1 = {nm: rt.compile(lambda x, S=sets[nm]: MF.run_v2r1(x, S["dop"], "i0")) for nm in sets}
    for T in T_SELF:
        live = mixed_live(T)
        fidx = K3.fill_index(live, GROUPS)
        live_d, fidx_d = live.to(dev), fidx.to(dev)
        src = DP.fill_sources(live, GROUPS)
        for nm in ("a", "h"):  # every rank runs both (ranks 1-3: their own set twice): the checks' collectives align
            S = sets[nm]
            beat(f"{label} self-test fold set {nm} T={T}")
            f_s0 = rt.compile(lambda x, lv, S=S: DP.fused_moe_block(x, S["wd"], lv, GROUPS, routed="fused_v2",
                                                                    tag="i0"))

            def one_fold(S=S, T=T, nm=nm, live=live, live_d=live_d, fidx=fidx, fidx_d=fidx_d, src=src, f_s0=f_s0):
                x = with_garbage(host_x[T][0], live, "nan")
                xf = DP.fill_padded(x, live, GROUPS)
                xd = x.to(dev)
                tw, ti = cpu(f_router(xf.to(dev)))
                yr, ir = cpu(f_r1[nm](xf.to(dev)))
                r = dict(r1_ids_vs_router=bits(ir.long(), ti.long()))
                for v in ("s3f", "s4f"):
                    y, ids = cpu(single(v, nm, T)(xd, fidx_d))
                    r[f"{v}_bits_vs_r1"] = bits(y, yr)
                    r[f"{v}_ids_vs_r1"] = bits(ids.long(), ir.long())
                    if v == "s4f":
                        r.update(routed_checks(S, xf, tw, ti, y))
                y3, i3 = cpu(single("s3", nm, T)(xd, fidx_d))
                y4, i4 = cpu(single("s4", nm, T)(xd, fidx_d))
                s0 = f_s0(xd, live_d).cpu()
                r["s4_bits_vs_s3"] = bits(y4, y3)
                r["s3_ids_vs_r1"] = bits(i3.long(), ir.long())
                r["s4_ids_vs_r1"] = bits(i4.long(), ir.long())
                r["s4_nonfinite"] = float(not bool(torch.isfinite(y4.float()).all()))
                r["s4_rel_s0"], r["s4_rowmax_s0"] = rel(y4, s0)
                ref = block_reference(S, xf, tw, ti)
                r["s4_rel_ref"], r["s0_rel_ref"] = rel(y4, ref)[0], rel(s0, ref)[0]
                r["s4_ref_excess"] = r["s4_rel_ref"] - r["s0_rel_ref"]
                r["s4_rows_bitwise_s0"] = float((y4.view(torch.int16) == s0.view(torch.int16)).all(1).float().mean())
                r["s4_pad_vs_src_bits"] = bits(y4, y4[src])
                yd, idd, dbg = cpu(single("s4_dbg", nm, T)(xd, fidx_d))
                want = K3.schedule(ti, S["es"], S["EL"], topk_w=tw)["dbg"]  # members: affinity > 0
                d = dbg.long()
                r["dbg_y_bits"] = bits(yd, y4)
                r["dbg_programs_differ"] = float(not torch.equal(d[0], d[1]))
                r["dbg_vs_host"] = float(d[0].tolist() != want)
                if r["dbg_vs_host"] or r["dbg_programs_differ"]:
                    print(f"[rank {rank}] s4 dbg set {S['epr']} T {T}: device {d.tolist()} host {want}", flush=True)
                r["repeat_bits"] = 0.0
                for _ in range(NREP):
                    r["repeat_bits"] += bits(cpu(single("s4", nm, T)(xd, fidx_d))[0], y4)
                    r["repeat_bits"] += bits(cpu(single("s3", nm, T)(xd, fidx_d))[0], y3)
                return r

            def ok_fold(m):
                zero = ("r1_ids_vs_router", "s3f_bits_vs_r1", "s3f_ids_vs_r1", "s4f_bits_vs_r1", "s4f_ids_vs_r1",
                        "s4_bits_vs_s3", "s3_ids_vs_r1", "s4_ids_vs_r1", "s4_nonfinite", "s4_pad_vs_src_bits",
                        "dbg_y_bits", "dbg_programs_differ", "dbg_vs_host", "repeat_bits")
                return (all(m[k] == 0 for k in zero) and p50.x8_ok(m) and m["s4_rel_s0"] < TOL_S0
                        and m["s4_rowmax_s0"] < ROW_S0 and m["s4_ref_excess"] < TOL_REF_EXCESS)

            if not check("fold", f"set {nm} T {T}", one_fold, ok_fold, ep=S["epr"]):
                bad.add(f"v2g:{nm}:{T}")

    beat(f"{label} self-test garbage / no live row")

    def one_garb():
        T = 384
        live = mixed_live(T)
        fidx_d = K3.fill_index(live, GROUPS).to(dev)
        xa = with_garbage(host_x[T][0], live, "nan")
        xb = with_garbage(host_x[T][0], live, "rand", seed=86)
        ya, ia = cpu(single("s4", "a", T)(xa.to(dev), fidx_d))
        yb, ib = cpu(single("s4", "a", T)(xb.to(dev), fidx_d))
        r = dict(garbage_bits=bits(ya, yb), garbage_ids=bits(ia.long(), ib.long()))
        T = 192
        dead = torch.zeros(T)
        fidx0 = K3.fill_index(dead, GROUPS)
        x0 = with_garbage(host_x[T][1], dead, "nan")
        y0, i0 = cpu(single("s4f", "a", T)(x0.to(dev), fidx0.to(dev)))
        yr, ir = cpu(f_r1["a"](torch.zeros(T, H, dtype=torch.bfloat16).to(dev)))
        y4, _ = cpu(single("s4", "a", T)(x0.to(dev), fidx0.to(dev)))
        r.update(nolive_fidx_all_neg=float(not bool((fidx0 < 0).all())), nolive_bits_vs_r1=bits(y0, yr),
                 nolive_ids_vs_r1=bits(i0.long(), ir.long()), nolive_nonfinite=float(not bool(torch.isfinite(
                     y4.float()).all())))
        return r

    if not check("garbage", "T 384 / 192", one_garb, lambda m: all(v == 0 for v in m.values())):
        bad.add("v2g")

    f_v2rt = rt.compile(lambda x, tw, ti: MF.run_v2_routes(x, tw, ti, A["dop2"], "q0"))
    for nm_, (L, r_) in J148_SETS.items():
        beat(f"{label} self-test hot routes {nm_}")

        def one_hot(L=L, r_=r_):
            T = T_MAX
            tw, ti = j148_routes(L, r_, T, es)
            xb = host_x[T][2]
            a = (xb.to(dev), tw.float().to(dev), ti.to(torch.int32).to(dev))
            y3, i3, d3 = cpu(single("s3rt_dbg", "a", T, "routes")(*a))
            y4, i4, d4 = cpu(single("s4rt_dbg", "a", T, "routes")(*a))
            y4s, _ = cpu(single("s4rt", "a", T, "routes")(*a))
            yv, _ = cpu(f_v2rt(*a))
            sch = K3.schedule(ti, es, EL)
            r = dict(s4_bits_vs_s3=bits(y4, y3), s3_bits_vs_v2routes=bits(y3, yv), s4_dbg_y_bits=bits(y4s, y4),
                     ids_echo_bad=float(not torch.equal(i4.long(), ti.long())),
                     dbg_programs_differ=float(not torch.equal(d4[0], d4[1])),
                     dbg_vs_host=float(d4[0].tolist() != sch["dbg"]),
                     s3_dbg_vs_host=float(d3[0].tolist() != K3.schedule(ti, es, EL, hot=False)["dbg"]),
                     hot_trips=float(sch["hot_trips"]), full_trips=float(sch["full_trips"]))
            if r["dbg_vs_host"] or r["dbg_programs_differ"]:
                print(f"[rank {rank}] s4rt dbg {L}/{r_}: device {d4.tolist()} host {sch['dbg']}", flush=True)
            r.update(routed_checks(A, xb, tw, ti, y4))
            yr, _ = cpu(single("s4rt", "a", T, "routes")(xb.roll(ROLL, 0).to(dev), tw.roll(ROLL, 0).float().to(dev),
                                                         ti.roll(ROLL, 0).to(torch.int32).to(dev)))
            r["roll_bits"] = bits(yr.roll(-ROLL, 0), y4)
            r["repeat_bits"] = sum(bits(cpu(single("s4rt", "a", T, "routes")(*a))[0], y4) for _ in range(5))
            return r

        if not check("hot", nm_, one_hot,
                     lambda m: (all(m[k] == 0 for k in ("s4_bits_vs_s3", "s3_bits_vs_v2routes", "s4_dbg_y_bits",
                                                        "ids_echo_bad", "dbg_programs_differ", "dbg_vs_host",
                                                        "s3_dbg_vs_host", "roll_bits", "repeat_bits"))
                                and p50.x8_ok(m))):
            bad.add("v2g_routes")

    # the timed region form: 4 instances in one NEFF
    for v, nm, T in (("s3", "a", 384), ("s4", "a", 384), ("s4", "h", 384), ("s3", "h", 384), ("s4", "a", 192)):
        beat(f"{label} self-test region {v} set {nm} T={T}")
        live = torch.ones(T)
        fidx_d = K3.fill_index(live, GROUPS).to(dev)
        f_all = rt.compile(p65.make_chain(max(KS), lambda x, j, fd, v=v, S=sets[nm]: launch(v, TAGS[j % 4], S, x,
                                                                                            fidx=fd), ret_all=True))

        def one_region(v=v, nm=nm, T=T, f_all=f_all, fidx_d=fidx_d):
            xs = host_x[T][:max(KS)].contiguous()
            _, ys, ids = cpu(f_all(xs.to(dev), fidx_d))
            r = dict(y_bits=0.0, ids_differ=0.0)
            for j, xj in enumerate(p65.chain_inputs(xs, ys)):
                y1, i1 = cpu(single(v, nm, T)(xj.contiguous().to(dev), fidx_d))
                r["y_bits"] += bits(ys[j], y1)
                r["ids_differ"] += bits(ids[j], i1)
            return r

        if not check("region", f"{v} set {nm} T {T} K {max(KS)}", one_region,
                     lambda m: m["y_bits"] == 0 and m["ids_differ"] == 0):
            bad.add(f"v2g:{nm}:{T}")
    if failures:
        B.row(name="selftest_failures", part="selftest", failures=failures, not_timed=sorted(bad))
    gc.collect()

    # ---- 2. timing (rank 0's executions; every rank runs its own sets)
    xs_dev = {T: X[:, :T].contiguous().to(dev) for T in T_SELF}

    def skip(name, key):
        out = key in bad or "v2g" in bad or (key == "v2g_routes" and "v2g_routes" in bad)
        if out:
            B.row(name=name, part="time", error="not timed: its self-test failed")
        return out

    def time_chain(name, kind, layer, args, alone=False, **meta):
        if alone and rank != 0:  # rank 0 alone: the other ranks run a trivial region in its place
            fns = {k: rt.compile(lambda xs, *a: xs[0, :1] * 0.5) for k in KS}
        else:
            fns = {k: rt.compile(p65.make_chain(k, layer)) for k in KS}
        B.run(name, fns, args, part="time", kind=kind, layer=pack["layer"], **meta)
        del fns
        gc.collect()

    for T, nms in ((384, ("a", "h")), (192, ("a",))):
        live_d = torch.ones(T).to(dev)
        fidx_d = K3.fill_index(torch.ones(T), GROUPS).to(dev)
        for nm in nms:
            S = sets[nm]
            sfx = f"{'typ' if nm == 'a' else 'hot'}_T{T}"
            meta = dict(T=T, set=nm, ep_rank0=S["epr"] if rank == 0 else None)
            if not skip(f"S0_{sfx}", f"v2g:{nm}:{T}"):
                time_chain(f"S0_{sfx}", "S0", lambda x, j, lv, S=S: (DP.fused_moe_block(
                    x, S["wd"], lv, GROUPS, routed="fused_v2", tag=MF.V2_TAGS[j % 4]), None), (xs_dev[T], live_d),
                    **meta)
            if T == 384:
                time_chain(f"S1_{sfx}", "S1", lambda x, j, S=S: MF.run_v2r1(x, S["dop"], MF.V2_TAGS[j % 4]),
                           (xs_dev[T],), **meta)
                time_chain(f"S2_{sfx}", "S2", lambda x, j, S=S: MF.run_v2(x, S["dop2"], MF.V2_TAGS[j % 4]),
                           (xs_dev[T],), **meta)
            for v in ("s3", "s4"):
                if not skip(f"{v.upper()}_{sfx}", f"v2g:{nm}:{T}"):
                    time_chain(f"{v.upper()}_{sfx}", v.upper(), lambda x, j, fd, v=v, S=S: launch(
                        v, TAGS[j % 4], S, x, fidx=fd), (xs_dev[T], fidx_d), **meta)
    T = 384
    meta = dict(T=T, set="a")
    for v in ("g2", "g2_dma", "g2_pe"):
        time_chain(f"{v}_typ_T{T}", v, lambda x, j, v=v: launch(v, TAGS[j % 4], A, x), (xs_dev[T],), **meta)
    time_chain(f"S2alone_typ_T{T}", "S2alone", lambda x, j: MF.run_v2(x, A["dop2"], MF.V2_TAGS[j % 4]),
               (xs_dev[T],), alone=True, **meta)
    routes = {"text": [M.moe_router_torch_topk_first(X[j, :T], gate)[:2] for j in range(max(KS))]}
    for nm_ in J148_TIMED:
        L, r_ = J148_SETS[nm_]
        routes[nm_] = [j148_routes(L, r_, T, es, seed=j) for j in range(max(KS))]
    for case, rr in routes.items():
        ti = torch.stack([b[1] for b in rr]).to(torch.int32).to(dev)
        tw = torch.stack([b[0] for b in rr]).float().to(dev)
        for v in ("s3rt", "s4rt"):
            if not skip(f"{v}_{case}_T{T}", "v2g_routes"):
                time_chain(f"{v}_{case}_T{T}", v, lambda x, j, ti, tw, v=v: launch(v, TAGS[j % 4], A, x,
                                                                                  routes=(tw[j], ti[j])),
                           (xs_dev[T], ti, tw), case=case, **meta)
    if failures:
        raise RuntimeError(f"self-test failed (not timed: {sorted(bad)}): {failures}")


# ------------------------------------------------------------------------------------------- summary
def summarize(out_dir: Path) -> dict:
    p = Path(out_dir) / ROWS_FILE
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []
    S = dict(pred=PRED, go=GO, kill=KILL, points={}, selftest=[], errors=[], routing=None)
    for r in rows:
        if r.get("part") == "selftest":
            if r.get("name") == "routing_stats":
                S["routing"] = r.get("rank0")
            else:
                S["selftest"].append({k: v for k, v in r.items() if k not in ("cores", "time", "group", "world",
                                                                             "chips")})
        if "error" in r:
            S["errors"].append(dict(name=r.get("name"), error=r["error"]))
        if r.get("part") == "time" and "t_ms" in r:
            pl = p65.per_launch(r)
            if pl:
                S["points"][r["name"]] = dict(pl, kind=r.get("kind"), T=r.get("T"))
    S["selftest_ok"] = (bool(S["selftest"]) and all(s.get("ok", True) for s in S["selftest"])
                        and not any(s.get("name") == "selftest_failures" for s in S["selftest"]))
    us = {k: v["per_launch_us"] for k, v in S["points"].items()}
    d = {}

    def diff(nm, a, b, scale=1.0):
        if us.get(a) is not None and us.get(b) is not None:
            d[nm] = (us[a] - us[b]) * scale

    for st in ("typ", "hot"):
        diff(f"S0_minus_S4_{st}", f"S0_{st}_T384", f"S4_{st}_T384")
        diff(f"S0_minus_S3_{st}", f"S0_{st}_T384", f"S3_{st}_T384")
        diff(f"S3_minus_S4_{st}", f"S3_{st}_T384", f"S4_{st}_T384")
        diff(f"S0_minus_S1_{st}", f"S0_{st}_T384", f"S1_{st}_T384")  # the glue
        diff(f"S1_minus_S2_{st}", f"S1_{st}_T384", f"S2_{st}_T384")  # the r1 layout
        diff(f"S3_minus_S1_{st}", f"S3_{st}_T384", f"S1_{st}_T384")  # the in-kernel fill + slice
    diff("S0_minus_S4_T192", "S0_typ_T192", "S4_typ_T192")
    diff("S0hot_minus_S0typ", "S0_hot_T384", "S0_typ_T384")
    diff("S4hot_minus_S4typ", "S4_hot_T384", "S4_typ_T384")
    diff("dma_minus_g2", "g2_dma_typ_T384", "g2_typ_T384")
    diff("pe_minus_g2", "g2_pe_typ_T384", "g2_typ_T384")
    diff("S2alone_minus_S2", "S2alone_typ_T384", "S2_typ_T384")
    for case in J148_TIMED:  # per trip: (case - text) / trips (L31r30: 2 hot trips; L15r17: 2 full trips, fallback)
        diff(f"s3rt_trip_us_{case}", f"s3rt_{case}_T384", "s3rt_text_T384", 0.5)
        diff(f"s4rt_trip_us_{case}", f"s4rt_{case}_T384", "s4rt_text_T384", 0.5)
    S["derived"] = d
    v = {}
    need = ("S0_minus_S4_hot", "S0_minus_S4_typ", "S0_minus_S4_T192")
    if all(k in d for k in need):
        trip_gain = d.get("S3_minus_S4_hot", 0.0)
        v["region_ms"] = 4 * (GO["hot_share"] * GO["kappa"] * trip_gain + d["S0_minus_S4_typ"]) / 1000.0
        v["go"] = bool(S["selftest_ok"] and d["S0_minus_S4_hot"] >= GO["S0hot_minus_S4hot"]
                       and d["S0_minus_S4_typ"] >= GO["S0typ_minus_S4typ"]
                       and d["S0_minus_S4_T192"] >= GO["S0_192_minus_S4_192"] and v["region_ms"] >= GO["region_ms"])
        v["kill"] = bool(not S["selftest_ok"] or d["S0_minus_S4_hot"] < KILL["S0hot_minus_S4hot"]
                         or d["S0_minus_S4_typ"] < KILL["S0typ_minus_S4typ"])
        v["partial_b_alone"] = bool(trip_gain >= 90.0 and d.get("S0_minus_S3_typ", 0.0) < 40.0)
        v["adopt_v2_layout"] = bool(d.get("S1_minus_S2_typ", 0.0) > 25.0)
    elif not S["selftest_ok"]:
        v["kill"] = True
    S["verdict"] = v
    return S


def print_summary(S: dict) -> None:
    print(f"== p86: self-tests ok {S.get('selftest_ok')}", flush=True)
    for k, v in S["points"].items():
        print(f"   {k:22s} {v['per_launch_us']:8.1f} us/launch (t4/4)   slope {v.get('slope_us', float('nan')):8.1f}"
              f"   t1 {v.get('t1_us', float('nan')):8.1f}", flush=True)
    print(f"   derived: {json.dumps(S.get('derived'))}", flush=True)
    print(f"   verdict: {json.dumps(S.get('verdict'))}", flush=True)
    print(f"   routing (rank 0 schedules): {json.dumps(S.get('routing'))[:3000]}", flush=True)
    for e in S["errors"]:
        print(f"   ERROR {e}", flush=True)
    print("P86_SUMMARY " + json.dumps(S, default=str)[:8000], flush=True)


# ------------------------------------------------------------------------------------------- driver
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--model-dir", default=os.environ.get("QWEN_MODEL_DIR", "/model"))
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--stall", type=float, default=600.0)
    ap.add_argument("--deadline", type=float, default=2400.0, help="seconds for the process group")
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
    print(json.dumps(dict(probe="p86", cores=cores, chips=common.chip_layout(cores), args=vars(a),
                          env=common.env_meta())), flush=True)
    x_path = Path(common.fresh_tmp("p86_x_")) / "x.pt"
    torch.save(text_proxy_rows(a.model_dir, N_BLOCKS * T_MAX).view(N_BLOCKS, T_MAX, H).contiguous(), x_path)
    hb = Path(common.fresh_tmp("hb_p86_"))
    pack = dict(hb=str(hb), out=str(out / ROWS_FILE), iters=a.iters, repeats=a.repeats, warm=a.warm, label="p86",
                cores=cores, x_path=str(x_path), model_dir=a.model_dir, layer=a.layer)
    t = time.time()
    print(f"PROGRESS p86 cores={cores}", flush=True)
    rc = common.spawn_watched(rank_main, cores, pack, hb, a.stall, "p86", deadline_s=a.deadline)
    print(f"[p86] rc={rc} after {time.time() - t:.0f} s", flush=True)
    S = summarize(out)
    (out / "p86_summary.json").write_text(json.dumps(S, indent=1, default=str))
    print_summary(S)
    print(f"P86_EXIT {rc}", flush=True)
    return rc


if __name__ == "__main__":
    common.main_guard(main)
