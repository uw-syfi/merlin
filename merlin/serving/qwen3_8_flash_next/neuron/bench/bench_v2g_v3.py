"""4-core Trainium2 A/B microbenchmark + silicon self-test for Decode MoE v2g V3 (`s5`) and V4 (`s6`: static
contiguous weight DMA `st_w` + overlapped shared slice `ov_sh` + flipped down `dn_flip` + fast non-overflow schedule
`fast_sch` + contract-compliant FP8 x FP8 double_row down `dr_dn`, with `r1` vs `v2` weight layout and full
stage-breakdown ablations) at served decode shapes (`T = 512` B16 K=3, `T = 384` B16 K=2, `T = 128` MTP pass 2..3),
EP32 (`EL = 16`).

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_v2g_v3                 # default: --suite v4
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_v2g_v3 --suite v3
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_v2g_v3 --summarize <dir>

Runs on 1 chip (4 LNC2 logical cores = 4 EP32 ranks), no collectives:
  - `--suite v4` (default):
    1. Device self-tests on all 4 ranks at `T in (128, 512)` (mixed NaN-padded + crafted `hot` / `hot2` / `fallback`
       + `no_live` + B05 repeat invariance):
       - `s6_gu` bitwise `s5` (`0` differing bits!), `s6_gu_v2` bitwise `s6_gu`, `s6_gu_dbg` schedule exact;
       - `s6` (`dr_dn=True`) `ids` bitwise `s5`, `s6_v2` bitwise `s6`, `ref_delta` vs FP32 block reference.
    2. Stage-breakdown ablations at `T = 512` (`s5`, `s5_front`, `s5_dma`, `s5_pe`, `s5_nosh`, `s5_v2`) +
       incremental V4 ladder (`s6_stw`, `s6_stw_v2`, `s6_dma_stw`, `s6_dma_stw_v2`, `s6_ov`, `s6_ov_v2`, `s6_gu`,
       `s6_gu_v2`, `s6_nofs`, `s6_nofs_v2`, `s6`, `s6_v2`, `s6_pe`) across `T = 512, 384, 128` (typ & hot).
  - `--suite v3`: original V3 (`s5` vs `s4`) self-test + timing suite.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common
from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import p0a, p65, p86

H = 2560
E = 512
EP = 32
EL = E // EP
EP_RANKS = p86.EP_RANKS
HOT_RANKS = p86.HOT_RANKS
GROUPS = 8
T_MAX = 512
N_BLOCKS = 4
KS = (1, 4)
TAGS = ("i0", "i1", "i2", "i3")
ROWS_FILE = "v2g_v3_rows.jsonl"
TIMED_VARIANTS = (
    "s4", "s5", "s5_f32c", "s5_v2", "s4rt", "s5rt", "s5rt_bf16",
    "s5_front", "s5_dma", "s5_pe", "s5_nosh",
    "s6_stw", "s6_stw_v2", "s6_dma_stw", "s6_dma_stw_v2",
    "s6_ov", "s6_ov_v2", "s6_gu", "s6_gu_v2",
    "s6_nofs", "s6_nofs_v2", "s6", "s6_v2", "s6_pe",
    "x_front_nofill", "x_front_nosh", "x_front_rt", "x_front_notopk", "x_front_nohot",
    "x_front_nocomb", "x_front_nosch",
    "x_pe_setup", "x_pe_gu", "x_pe_silu", "x_pe_noloop", "x_pe_1loop", "x_pe_2loop",
    "s7_fe", "s7_sc", "s7_p2", "s7", "s7_v2", "s7_front", "s7_pe",
    "s8_1l", "s8_1l_v2", "s8_m16", "s8_m16_v2", "s8_m32", "s8_m32_v2",
    "s8_m32_front", "s8_m32_pe", "s8_m32_noloop",
    "s9_h1", "s9_h1_v2", "s9_uni1", "s9_uni1_v2", "s9_uni", "s9_uni_v2",
    "s9_uni_f32c", "s9_uni_front", "s9_uni_pe", "s9_uni_noloop",
    "x_f1_base", "x_f1_quant",
    "s10_n2", "s10_n2_v2", "s10_n2_front", "s10_n2_pe", "s10_n2_noloop", "s10_n3",
    "s10_c2", "s10_c2_v2", "s10_c2_front",
    "s10_mm", "s10_mm_v2", "s10_mm_front", "s10_mm_pe", "s10_mm_noloop",
    "s10_h1_mm", "s10_h1_mm_v2",
    "s11_n3_c2", "s11_n3_c2_v2", "s11_n3_c2_front",
    "s11_p1", "s11_p1_v2", "s11_p1_front",
    "s11_sc", "s11_sc_v2", "s11_sc_front",
    "s11", "s11_v2", "s11_front", "s11_pe", "s11_noloop",
    "s11_sty", "s11_sty_v2", "s11_sty_front",
    "s11_sc_sty", "s11_sc_sty_v2",
)
DBG_VARIANTS = ("s4rt_dbg", "s5rt_dbg", "s6_gu_dbg", "s6_dbg", "s7_dbg", "s9_uni_dbg", "s10_n2_dbg", "s10_mm_dbg",
                "s11_dbg", "s11_sc_sty_v2_dbg")


def _make_kernels() -> dict:
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    except ImportError:
        return {}
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g_nki as K3

    h = K3.source_hash()
    out = {}
    for v in TIMED_VARIANTS:
        for t in TAGS:
            out[f"{v}@{t}"] = wrap_nki(nki.jit(K3.entry(v, f"{t}_{h}")))
    for v in DBG_VARIANTS:
        out[f"{v}@i0"] = wrap_nki(nki.jit(K3.entry(v, f"i0_{h}")))
    return out


_KERNELS = _make_kernels()


def launch(variant: str, tag: str, S: dict, x, fidx=None, routes=None):
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g_nki as K3

    kw = K3.VARIANTS[variant]
    rt_ = kw.get("routes", False)
    op_d = S["dop2"] if kw.get("wlay") == "v2" else S["dop"]
    a = K3.args(x, op_d, fidx=fidx if kw.get("fill", True) else None,
                sh=S["dsh"] if kw.get("shared", True) and not rt_ else None,
                topk_w=routes[0] if rt_ else None, topk_ids=routes[1] if rt_ else None)
    return _KERNELS[f"{variant}@{tag}"][MF.NPROG](*a)


def _routes_for_T(layer: int, src_rank: int, T: int, es: int, seed: int = 0):
    import torch

    if T <= 384:
        return p86.j148_routes(layer, src_rank, T, es, seed=seed)
    tw0, ti0 = p86.j148_routes(layer, src_rank, 384, es, seed=seed)
    extra = T - 384
    return torch.cat([tw0, tw0[:extra]], 0).contiguous(), torch.cat([ti0, ti0[:extra]], 0).contiguous()


def rank_main(rank: int, world: int, pack: dict) -> None:
    beat = common.Beat(pack["hb"], rank)
    torch, dist, rt, wg, dev = p0a._setup_rank(rank, "v2g_v3")

    from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import load_moe
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g as V2G
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g_nki as K3

    label = pack["label"]
    B = p0a.Bench(rank, world, beat, pack["out"], pack["iters"], pack["repeats"], pack["warm"], label, pack["cores"])
    X = torch.load(pack["x_path"])  # [N_BLOCKS, T_MAX, H] bf16
    sets = {}
    for nm, epr in (("a", EP_RANKS[rank]), ("h", HOT_RANKS[rank])):
        if nm == "h" and epr == EP_RANKS[rank]:
            sets["h"] = sets["a"]
            continue
        beat(f"{label} load weights (layer {pack['layer']}, EP32 rank {epr})")
        host = load_moe(pack["model_dir"], pack["layer"], epr, world=EP, ep=EP)
        op = MF.fused_operands(host)
        sw = {k: host[k].to(torch.bfloat16) for k in V2G.SH_KEYS}
        sh = K3.shared_slice(*(sw[k] for k in V2G.SH_KEYS))
        dop = {k: v.to(dev) for k, v in op.items()}
        op2 = MF.v2_operands(op)
        dop2 = dict(dop, w_gu=op2["w_gu"].to(dev), w_dn=op2["w_dn"].to(dev))
        dsh = tuple(t.to(dev) for t in sh)
        wd = ({f"f_{k}": v for k, v in dop.items()}
              | {k: v.to(dev) for k, v in sw.items()}
              | dict(f_sh_gt=dsh[0], f_sh_dn=dsh[1], gate=host["gate"].to(torch.bfloat16).to(dev)))
        host_pack = dict(ref={k: host[k] for k in ("w_gu", "w_gu_s", "w_down", "w_down_s")},
                         wpc=MF.pc_from_operands(op), sh=sw, gate=host["gate"].to(torch.bfloat16),
                         es=int(host["expert_start"]))
        sets[nm] = dict(epr=epr, host=host, host_pack=host_pack, es=int(host["expert_start"]),
                        dop=dop, dop2=dop2, dsh=dsh, wd=wd)
    A = sets["a"]
    es = A["es"]
    gate = A["host"]["gate"].to(torch.bfloat16)
    failures = []

    def run_fn(fn, *args):
        return [t.cpu() for t in rt.compile(fn)(*args)]

    suite = pack.get("suite", "v4")

    def time_chain(name, kind, layer, args, **meta):
        fns = {k: rt.compile(p65.make_chain(k, layer)) for k in KS}
        B.run(name, fns, args, part="time", kind=kind, layer=pack["layer"], **meta)
        del fns
        gc.collect()

    xs_dev = {T: X[:, :T].contiguous().to(dev) for T in (128, 384, 512)}

    if suite == "v9_ship":
        from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP

        def _make_live_mixed_ship(T):
            N = T // GROUPS
            lv = torch.ones(T, dtype=torch.float32)
            for gg in range(GROUPS):
                if gg == 2:
                    lv[gg * N:(gg + 1) * N] = 0.0
                else:
                    lv[gg * N + max(1, N - max(2, N // 4)):(gg + 1) * N] = 0.0
            return lv

        # ---- 1. V9 Ship Hero (s11_sc_sty, s11_sc_sty_v2) 6-regime 4-rank silicon self-tests (0.0 max_abs vs s5!)
        for ci, (Tc, ckind) in enumerate([(128, "mixed"), (512, "mixed"), (512, "hot"), (512, "hot2"),
                                          (512, "fallback"), (512, "none")]):
            beat(f"{label} selftest_v9_ship T={Tc} {ckind}")
            c_err = None
            m = {}
            try:
                if ckind == "mixed":
                    lv = _make_live_mixed_ship(Tc)
                    xb = X[0, :Tc].clone()
                    xb[lv < 0.5] = float("nan")
                    xb_alt = X[0, :Tc].clone()
                    xb_alt[lv < 0.5] = 1e4
                elif ckind == "none":
                    lv = torch.zeros(Tc, dtype=torch.float32)
                    xb = X[0, :Tc].clone()
                    xb[:] = float("nan")
                    xb_alt = None
                else:
                    lv = torch.ones(Tc, dtype=torch.float32)
                    xb, _ = V2G.crafted_rows(Tc, ckind, gate, es, EL, seed=1750 + Tc + ci, hot2=True)
                    xb_alt = None
                fidx_h = K3.fill_index(lv, GROUPS)
                xd, fd = xb.contiguous().to(dev), fidx_h.to(dev)
                f_s5 = rt.compile(lambda x_, f_: launch("s5", "i0", A, x_, fidx=f_))
                f_r1 = rt.compile(lambda x_, f_: launch("s11_sc_sty", "i0", A, x_, fidx=f_))
                f_v2 = rt.compile(lambda x_, f_: launch("s11_sc_sty_v2", "i0", A, x_, fidx=f_))
                y5, i5 = [t.cpu() for t in f_s5(xd, fd)]
                yr1, ir1 = [t.cpu() for t in f_r1(xd, fd)]
                yv2, iv2 = [t.cpu() for t in f_v2(xd, fd)]
                yv2_rep, _ = [t.cpu() for t in f_v2(xd, fd)]
                m = dict(
                    r1_maxabs=float((yr1.float() - y5.float()).abs().max()),
                    v2_maxabs=float((yv2.float() - y5.float()).abs().max()),
                    v2_vs_r1_bits=float(p65.bits_differ(yv2, yr1) or (not torch.equal(iv2.long(), ir1.long()))),
                    rep_bits=float(p65.bits_differ(yv2, yv2_rep)),
                    ids_bad=float((not torch.equal(ir1.long(), i5.long()))
                                  or (not torch.equal(iv2.long(), i5.long()))),
                    nonfinite=float((not bool(torch.isfinite(yr1.float()).all()))
                                    or (not bool(torch.isfinite(yv2.float()).all()))),
                    v2_bits_vs_s5=float(p65.bits_differ(yv2, y5)),
                )
                if xb_alt is not None:
                    xd_alt = xb_alt.contiguous().to(dev)
                    yv2_alt = f_v2(xd_alt, fd)[0].cpu()
                    m["garb_bits"] = float(p65.bits_differ(yv2, yv2_alt))
                else:
                    m["garb_bits"] = 0.0
                if ckind == "none":
                    m["pad_bits"] = 0.0
                    m["nolive_nz"] = float((not bool((yr1.float() == 0).all()))
                                           or (not bool((yv2.float() == 0).all())))
                else:
                    src = DP.fill_sources(lv, GROUPS)
                    m["pad_bits"] = float(p65.bits_differ(yv2, yv2[src]))
                    m["nolive_nz"] = 0.0
                if ckind in ("hot", "hot2", "fallback"):
                    _, _, dsh = run_fn(lambda x_, f_: launch("s11_sc_sty_v2_dbg", "i0", A, x_, fidx=f_), xd, fd)
                    sch = K3.schedule(i5.long(), es, EL, hot2=True)
                    m["dbg_bad"] = float((not torch.equal(dsh[0], dsh[1])) or (dsh[0].tolist() != sch["dbg"]))
                    m["h1_trips"] = float(sch["hot1_trips"])
                    m["h2_trips"] = float(sch["hot2_trips"])
                    m["fu_trips"] = float(sch["full_trips"])
                else:
                    m["dbg_bad"] = m["h1_trips"] = m["h2_trips"] = m["fu_trips"] = 0.0
            except Exception as e:  # noqa: BLE001
                c_err = f"{type(e).__name__}: {str(e)[:600]}"
            keys = ("r1_maxabs", "v2_maxabs", "v2_vs_r1_bits", "rep_bits", "ids_bad", "nonfinite",
                    "garb_bits", "pad_bits", "nolive_nz", "dbg_bad",
                    "v2_bits_vs_s5", "h1_trips", "h2_trips", "fu_trips")
            vec = torch.tensor([float(m.get(k, float("inf"))) for k in keys] + [1.0 if c_err else 0.0],
                               dtype=torch.float64)
            dist.all_reduce(vec, op=dist.ReduceOp.MAX)
            gm = dict(zip(keys, vec[:-1].tolist()))
            ok = (vec[-1].item() == 0.0 and all(gm[k] == 0.0 for k in keys[:10]))
            B.row(name=f"selftest_v9_ship_T{Tc}_{ckind}", part="selftest", ok=ok, rank0_error=c_err, **gm)
            if not ok:
                failures.append(f"v9_ship T={Tc} {ckind}: {gm} {c_err or ''}")
        if failures:
            raise RuntimeError(f"v2g V9 ship self-test failed: {failures}")
        gc.collect()

        # ---- 2. Fast ~2.5 min V9 Ship A/B (s5 vs s9_uni vs s11_sty_v2 vs s11_sc_sty vs s11_sc_sty_v2)
        fidx_cache = {T: K3.fill_index(torch.ones(T), GROUPS).to(dev) for T in (128, 384, 512)}
        xh2_512 = torch.stack([V2G.crafted_rows(512, "hot2", gate, es, EL, seed=2300 + j, hot2=True)[0]
                               for j in range(max(KS))], 0).contiguous().to(dev)
        ship_plan = [
            (512, "a", "typ", ("s5", "s9_uni", "s11_sty_v2", "s11_sc_sty", "s11_sc_sty_v2")),
            (512, "h", "hot", ("s5", "s9_uni", "s11_sty_v2", "s11_sc_sty", "s11_sc_sty_v2")),
            (512, "a", "hot2", ("s5", "s9_uni", "s11_sty_v2", "s11_sc_sty_v2")),
            (384, "h", "hot", ("s5", "s9_uni", "s11_sty_v2", "s11_sc_sty_v2")),
            (128, "a", "typ", ("s5", "s9_uni", "s11_sty_v2", "s11_sc_sty_v2")),
        ]
        for T, nm, rkind, variants in ship_plan:
            S = sets[nm]
            xd_run = xh2_512 if rkind == "hot2" else xs_dev[T]
            sfx = f"{rkind}_T{T}"
            for v in variants:
                time_chain(f"{v}_{sfx}", v, lambda x, j, fd, v=v, S=S: launch(v, TAGS[j % 4], S, x, fidx=fd),
                           (xd_run, fidx_cache[T]), T=T, set=rkind)
        return

    if suite == "v9":
        from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP

        def _make_live_mixed_v9(T):
            N = T // GROUPS
            lv = torch.ones(T, dtype=torch.float32)
            for gg in range(GROUPS):
                if gg == 2:
                    lv[gg * N:(gg + 1) * N] = 0.0
                else:
                    lv[gg * N + max(1, N - max(2, N // 4)):(gg + 1) * N] = 0.0
            return lv

        # ---- 1. V9 (s11_n3_c2, s11_p1, s11_sc, s11, s11_v2, s11_sty_v2) 6-regime 4-rank silicon self-tests (100% exact!)
        for ci, (Tc, ckind) in enumerate([(128, "mixed"), (512, "mixed"), (512, "hot"), (512, "hot2"),
                                          (512, "fallback"), (512, "none")]):
            beat(f"{label} selftest_v9 T={Tc} {ckind}")
            c_err = None
            m = {}
            try:
                if ckind == "mixed":
                    lv = _make_live_mixed_v9(Tc)
                    xb = X[0, :Tc].clone()
                    xb[lv < 0.5] = float("nan")
                    xb_alt = X[0, :Tc].clone()
                    xb_alt[lv < 0.5] = 1e4
                elif ckind == "none":
                    lv = torch.zeros(Tc, dtype=torch.float32)
                    xb = X[0, :Tc].clone()
                    xb[:] = float("nan")
                    xb_alt = None
                else:
                    lv = torch.ones(Tc, dtype=torch.float32)
                    xb, _ = V2G.crafted_rows(Tc, ckind, gate, es, EL, seed=1700 + Tc + ci, hot2=True)
                    xb_alt = None
                fidx_h = K3.fill_index(lv, GROUPS)
                xd, fd = xb.contiguous().to(dev), fidx_h.to(dev)
                f_s5 = rt.compile(lambda x_, f_: launch("s5", "i0", A, x_, fidx=f_))
                f_n3 = rt.compile(lambda x_, f_: launch("s11_n3_c2", "i0", A, x_, fidx=f_))
                f_p1 = rt.compile(lambda x_, f_: launch("s11_p1", "i0", A, x_, fidx=f_))
                f_sc = rt.compile(lambda x_, f_: launch("s11_sc", "i0", A, x_, fidx=f_))
                f_11 = rt.compile(lambda x_, f_: launch("s11", "i0", A, x_, fidx=f_))
                f_11v = rt.compile(lambda x_, f_: launch("s11_v2", "i0", A, x_, fidx=f_))
                f_sty = rt.compile(lambda x_, f_: launch("s11_sty_v2", "i0", A, x_, fidx=f_))
                y5, i5 = [t.cpu() for t in f_s5(xd, fd)]
                yn3, in3 = [t.cpu() for t in f_n3(xd, fd)]
                yp1, ip1 = [t.cpu() for t in f_p1(xd, fd)]
                ysc, isc = [t.cpu() for t in f_sc(xd, fd)]
                y11, i11 = [t.cpu() for t in f_11(xd, fd)]
                y11_rep, _ = [t.cpu() for t in f_11(xd, fd)]
                y11v, i11v = [t.cpu() for t in f_11v(xd, fd)]
                ysty, isty = [t.cpu() for t in f_sty(xd, fd)]
                m = dict(
                    n3_maxabs=float((yn3.float() - y5.float()).abs().max()),
                    p1_maxabs=float((yp1.float() - y5.float()).abs().max()),
                    sc_maxabs=float((ysc.float() - y5.float()).abs().max()),
                    s11_maxabs=float((y11.float() - y5.float()).abs().max()),
                    s11_v2_bits=float(p65.bits_differ(y11v, y11) or (not torch.equal(i11v.long(), i11.long()))),
                    sty_bits=float(p65.bits_differ(ysty, y11) or (not torch.equal(isty.long(), i11.long()))),
                    rep_bits=float(p65.bits_differ(y11, y11_rep)),
                    ids_bad=float((not torch.equal(in3.long(), i5.long()))
                                  or (not torch.equal(ip1.long(), i5.long()))
                                  or (not torch.equal(isc.long(), i5.long()))
                                  or (not torch.equal(i11.long(), i5.long()))),
                    nonfinite=float((not bool(torch.isfinite(y11.float()).all()))
                                    or (not bool(torch.isfinite(ysty.float()).all()))),
                    s11_bits_vs_s5=float(p65.bits_differ(y11, y5)),
                )
                if xb_alt is not None:
                    xd_alt = xb_alt.contiguous().to(dev)
                    y11_alt = f_11(xd_alt, fd)[0].cpu()
                    m["garb_bits"] = float(p65.bits_differ(y11, y11_alt))
                else:
                    m["garb_bits"] = 0.0
                if ckind == "none":
                    m["pad_bits"] = 0.0
                    m["nolive_nz"] = float((not bool((y11.float() == 0).all()))
                                           or (not bool((ysty.float() == 0).all())))
                else:
                    src = DP.fill_sources(lv, GROUPS)
                    m["pad_bits"] = float(p65.bits_differ(y11, y11[src]) + p65.bits_differ(ysty, ysty[src]))
                    m["nolive_nz"] = 0.0
                if ckind in ("hot", "hot2", "fallback"):
                    _, _, d11 = run_fn(lambda x_, f_: launch("s11_dbg", "i0", A, x_, fidx=f_), xd, fd)
                    sch = K3.schedule(i5.long(), es, EL, hot2=True)
                    m["dbg_bad"] = float((not torch.equal(d11[0], d11[1])) or (d11[0].tolist() != sch["dbg"]))
                    m["h1_trips"] = float(sch["hot1_trips"])
                    m["h2_trips"] = float(sch["hot2_trips"])
                    m["fu_trips"] = float(sch["full_trips"])
                else:
                    m["dbg_bad"] = m["h1_trips"] = m["h2_trips"] = m["fu_trips"] = 0.0
            except Exception as e:  # noqa: BLE001
                c_err = f"{type(e).__name__}: {str(e)[:600]}"
            keys = ("n3_maxabs", "p1_maxabs", "sc_maxabs", "s11_maxabs", "s11_v2_bits", "sty_bits", "rep_bits",
                    "ids_bad", "nonfinite", "garb_bits", "pad_bits", "nolive_nz", "dbg_bad",
                    "s11_bits_vs_s5", "h1_trips", "h2_trips", "fu_trips")
            vec = torch.tensor([float(m.get(k, float("inf"))) for k in keys] + [1.0 if c_err else 0.0],
                               dtype=torch.float64)
            dist.all_reduce(vec, op=dist.ReduceOp.MAX)
            gm = dict(zip(keys, vec[:-1].tolist()))
            ok = (vec[-1].item() == 0.0 and all(gm[k] == 0.0 for k in keys[:13]))
            B.row(name=f"selftest_v9_T{Tc}_{ckind}", part="selftest", ok=ok, rank0_error=c_err, **gm)
            if not ok:
                failures.append(f"v9 T={Tc} {ckind}: {gm} {c_err or ''}")
        if failures:
            raise RuntimeError(f"v2g V9 self-test failed: {failures}")
        gc.collect()

        # ---- 2. V9 incremental cut attribution & full A/B timing across T=512 (typ/hot/hot2), T=384 (hot), T=128 (typ)
        fidx_cache = {T: K3.fill_index(torch.ones(T), GROUPS).to(dev) for T in (128, 384, 512)}
        xh2_512 = torch.stack([V2G.crafted_rows(512, "hot2", gate, es, EL, seed=2300 + j, hot2=True)[0]
                               for j in range(max(KS))], 0).contiguous().to(dev)

        v9_plan = [
            # Incremental front-end + loop-penalty attribution & full V9 ladder at T=512 (typical)
            (512, "a", "typ", ("s11_n3_c2_front", "s11_p1_front", "s11_sc_front", "s11_front", "s11_sty_front",
                               "s11_pe", "s11_noloop",
                               "s5", "s9_uni", "s10_c2_v2",
                               "s11_n3_c2", "s11_n3_c2_v2",
                               "s11_p1", "s11_p1_v2",
                               "s11_sc", "s11_sc_v2",
                               "s11", "s11_v2", "s11_sty", "s11_sty_v2")),
            # T=512 1-hot straggler (47/48 real 32-rank layers!)
            (512, "h", "hot", ("s5", "s9_uni", "s10_c2_v2",
                               "s11_n3_c2", "s11_n3_c2_v2",
                               "s11_p1_v2", "s11_sc_v2",
                               "s11", "s11_v2", "s11_sty_v2")),
            # T=512 2-hot straggler
            (512, "a", "hot2", ("s5", "s9_uni", "s11_n3_c2_v2", "s11", "s11_v2", "s11_sty_v2")),
            # T=384 (B16 K=2) hot straggler + T=128 (MTP p2..3)
            (384, "h", "hot", ("s5", "s9_uni", "s11_n3_c2_v2", "s11", "s11_v2", "s11_sty_v2")),
            (128, "a", "typ", ("s5", "s9_uni", "s11_n3_c2_v2", "s11", "s11_v2", "s11_sty_v2")),
        ]
        for T, nm, rkind, variants in v9_plan:
            S = sets[nm]
            xd_run = xh2_512 if rkind == "hot2" else xs_dev[T]
            sfx = f"{rkind}_T{T}"
            for v in variants:
                time_chain(f"{v}_{sfx}", v, lambda x, j, fd, v=v, S=S: launch(v, TAGS[j % 4], S, x, fidx=fd),
                           (xd_run, fidx_cache[T]), T=T, set=rkind)
        return

    if suite == "v8":
        from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP

        def _make_live_mixed_v8(T):
            N = T // GROUPS
            lv = torch.ones(T, dtype=torch.float32)
            for gg in range(GROUPS):
                if gg == 2:
                    lv[gg * N:(gg + 1) * N] = 0.0
                else:
                    lv[gg * N + max(1, N - max(2, N // 4)):(gg + 1) * N] = 0.0
            return lv

        # ---- 1. V8 (s10_n2, s10_c2, s10_mm, s10_mm_v2, s10_h1_mm) 6-regime 4-rank silicon self-tests
        for ci, (Tc, ckind) in enumerate([(128, "mixed"), (512, "mixed"), (512, "hot"), (512, "hot2"),
                                          (512, "fallback"), (512, "none")]):
            beat(f"{label} selftest_v8 T={Tc} {ckind}")
            c_err = None
            m = {}
            try:
                if ckind == "mixed":
                    lv = _make_live_mixed_v8(Tc)
                    xb = X[0, :Tc].clone()
                    xb[lv < 0.5] = float("nan")
                    xb_alt = X[0, :Tc].clone()
                    xb_alt[lv < 0.5] = 1e4
                elif ckind == "none":
                    lv = torch.zeros(Tc, dtype=torch.float32)
                    xb = X[0, :Tc].clone()
                    xb[:] = float("nan")
                    xb_alt = None
                else:
                    lv = torch.ones(Tc, dtype=torch.float32)
                    xb, _ = V2G.crafted_rows(Tc, ckind, gate, es, EL, seed=1600 + Tc + ci, hot2=True)
                    xb_alt = None
                fidx_h = K3.fill_index(lv, GROUPS)
                xd, fd = xb.contiguous().to(dev), fidx_h.to(dev)
                f_s5 = rt.compile(lambda x_, f_: launch("s5", "i0", A, x_, fidx=f_))
                f_n2 = rt.compile(lambda x_, f_: launch("s10_n2", "i0", A, x_, fidx=f_))
                f_n2v = rt.compile(lambda x_, f_: launch("s10_n2_v2", "i0", A, x_, fidx=f_))
                f_c2 = rt.compile(lambda x_, f_: launch("s10_c2", "i0", A, x_, fidx=f_))
                f_mm = rt.compile(lambda x_, f_: launch("s10_mm", "i0", A, x_, fidx=f_))
                f_mmv = rt.compile(lambda x_, f_: launch("s10_mm_v2", "i0", A, x_, fidx=f_))
                f_h1m = rt.compile(lambda x_, f_: launch("s10_h1_mm", "i0", A, x_, fidx=f_))
                y5, i5 = [t.cpu() for t in f_s5(xd, fd)]
                yn2, in2 = [t.cpu() for t in f_n2(xd, fd)]
                yn2v, in2v = [t.cpu() for t in f_n2v(xd, fd)]
                yc2, ic2 = [t.cpu() for t in f_c2(xd, fd)]
                ymm, imm = [t.cpu() for t in f_mm(xd, fd)]
                ymm_rep, _ = [t.cpu() for t in f_mm(xd, fd)]
                ymmv, immv = [t.cpu() for t in f_mmv(xd, fd)]
                yh1m, ih1m = [t.cpu() for t in f_h1m(xd, fd)]
                m = dict(
                    n2_maxabs_vs_s5=float((yn2.float() - y5.float()).abs().max()),
                    n2_v2_bits=float(p65.bits_differ(yn2v, yn2) or (not torch.equal(in2v.long(), in2.long()))),
                    c2_bits_vs_n2=float(p65.bits_differ(yc2, yn2) or (not torch.equal(ic2.long(), in2.long()))),
                    ids_bad=float((not torch.equal(in2.long(), i5.long()))
                                  or (not torch.equal(imm.long(), i5.long()))
                                  or (not torch.equal(ih1m.long(), i5.long()))),
                    mm_rep_bits=float(p65.bits_differ(ymm, ymm_rep)),
                    mm_v2_bits=float(p65.bits_differ(ymmv, ymm) or (not torch.equal(immv.long(), imm.long()))),
                    nonfinite=float((not bool(torch.isfinite(yn2.float()).all()))
                                    or (not bool(torch.isfinite(ymm.float()).all()))
                                    or (not bool(torch.isfinite(yh1m.float()).all()))),
                    mm_exact_maxabs=(float((ymm.float() - y5.float()).abs().max())
                                     if ckind in ("mixed", "hot", "none") else 0.0),
                    n2_bits_vs_s5=float(p65.bits_differ(yn2, y5)),
                    mm_bits_vs_s5=float(p65.bits_differ(ymm, y5)),
                )
                if xb_alt is not None:
                    xd_alt = xb_alt.contiguous().to(dev)
                    yn2_alt = f_n2(xd_alt, fd)[0].cpu()
                    ymm_alt = f_mm(xd_alt, fd)[0].cpu()
                    m["garb_bits"] = float(p65.bits_differ(yn2, yn2_alt) + p65.bits_differ(ymm, ymm_alt))
                else:
                    m["garb_bits"] = 0.0
                if ckind == "none":
                    m["pad_bits"] = 0.0
                    m["nolive_nz"] = float((not bool((yn2.float() == 0).all()))
                                           or (not bool((ymm.float() == 0).all()))
                                           or (not bool((yh1m.float() == 0).all())))
                    m["mm_rel_vs_s5"] = 0.0
                    m["h1m_rel_vs_s5"] = 0.0
                    m["mm_ref_delta"] = 0.0
                else:
                    src = DP.fill_sources(lv, GROUPS)
                    m["pad_bits"] = float(p65.bits_differ(yn2, yn2[src]) + p65.bits_differ(ymm, ymm[src]))
                    m["nolive_nz"] = 0.0
                    m["mm_rel_vs_s5"] = float(MF.rel_err(ymm, y5))
                    m["h1m_rel_vs_s5"] = float(MF.rel_err(yh1m, y5))
                    xf = DP.fill_padded(xb, lv, GROUPS)
                    tw_h, ti_h, _ = M.moe_router_torch_topk_first(xf, gate)
                    ref = V2G.block_reference(xf, tw_h, ti_h, A["host_pack"])
                    rm = V2G.ref_metrics(ymm, y5, ref, lv > 0.5)
                    m["mm_ref_delta"] = float(rm["ref_delta"])
                if ckind in ("hot", "hot2", "fallback"):
                    _, _, dn2 = run_fn(lambda x_, f_: launch("s10_n2_dbg", "i0", A, x_, fidx=f_), xd, fd)
                    _, _, dmm = run_fn(lambda x_, f_: launch("s10_mm_dbg", "i0", A, x_, fidx=f_), xd, fd)
                    sch = K3.schedule(i5.long(), es, EL, hot2=True)
                    m["dbg_bad"] = float((not torch.equal(dn2[0], dn2[1])) or (dn2[0].tolist() != sch["dbg"])
                                         or (not torch.equal(dmm[0], dmm[1])) or (dmm[0].tolist() != sch["dbg"]))
                    m["h1_trips"] = float(sch["hot1_trips"])
                    m["h2_trips"] = float(sch["hot2_trips"])
                    m["fu_trips"] = float(sch["full_trips"])
                else:
                    m["dbg_bad"] = m["h1_trips"] = m["h2_trips"] = m["fu_trips"] = 0.0
            except Exception as e:  # noqa: BLE001
                c_err = f"{type(e).__name__}: {str(e)[:600]}"
            keys = ("n2_maxabs_vs_s5", "n2_v2_bits", "c2_bits_vs_n2", "ids_bad", "mm_rep_bits", "mm_v2_bits",
                    "nonfinite", "mm_exact_maxabs", "garb_bits", "pad_bits", "nolive_nz", "dbg_bad",
                    "n2_bits_vs_s5", "mm_bits_vs_s5", "mm_rel_vs_s5", "h1m_rel_vs_s5", "mm_ref_delta",
                    "h1_trips", "h2_trips", "fu_trips")
            vec = torch.tensor([float(m.get(k, float("inf"))) for k in keys] + [1.0 if c_err else 0.0],
                               dtype=torch.float64)
            dist.all_reduce(vec, op=dist.ReduceOp.MAX)
            gm = dict(zip(keys, vec[:-1].tolist()))
            ok = (vec[-1].item() == 0.0
                  and all(gm[k] == 0.0 for k in keys[:12])
                  and gm["mm_rel_vs_s5"] < 1e-2
                  and gm["h1m_rel_vs_s5"] < 1e-2
                  and gm["mm_ref_delta"] < 8e-3)
            B.row(name=f"selftest_v8_T{Tc}_{ckind}", part="selftest", ok=ok, rank0_error=c_err, **gm)
            if not ok:
                failures.append(f"v8 T={Tc} {ckind}: {gm} {c_err or ''}")
        if failures:
            raise RuntimeError(f"v2g V8 self-test failed: {failures}")
        gc.collect()

        # ---- 2. Phase-1 / Front / Loop-penalty X-ray + V8 (s10_n2 / s10_c2 / s10_mm / s10_h1_mm) 4-in-1 timing
        fidx_cache = {T: K3.fill_index(torch.ones(T), GROUPS).to(dev) for T in (128, 384, 512)}
        xh2_512 = torch.stack([V2G.crafted_rows(512, "hot2", gate, es, EL, seed=2200 + j, hot2=True)[0]
                               for j in range(max(KS))], 0).contiguous().to(dev)

        v8_plan = [
            # Phase-1 / Front / Combine / Loop-penalty X-ray + full V8 A/B at T=512 (typical)
            (512, "a", "typ", ("x_f1_base", "x_f1_quant", "x_front_nosch",
                               "s9_uni_front", "s10_n2_front", "s10_c2_front", "s10_mm_front",
                               "s10_n2_pe", "s10_n2_noloop", "s10_mm_pe", "s10_mm_noloop",
                               "s5", "s9_uni", "s10_n3", "s10_n2", "s10_n2_v2",
                               "s10_c2", "s10_c2_v2", "s10_mm", "s10_mm_v2", "s10_h1_mm", "s10_h1_mm_v2")),
            # T=512 1-hot straggler (47/48 real 32-rank layers!)
            (512, "h", "hot", ("s5", "s9_uni", "s10_n2", "s10_n2_v2", "s10_c2", "s10_c2_v2",
                               "s10_mm", "s10_mm_v2", "s10_h1_mm", "s10_h1_mm_v2")),
            # T=512 2-hot straggler
            (512, "a", "hot2", ("s5", "s9_uni", "s10_n2", "s10_c2", "s10_mm", "s10_mm_v2")),
            # T=384 (B16 K=2) typ & hot + T=128 (MTP p2..3)
            (384, "a", "typ", ("s5", "s9_uni", "s10_n2", "s10_c2", "s10_mm", "s10_mm_v2", "s10_h1_mm")),
            (384, "h", "hot", ("s5", "s9_uni", "s10_n2", "s10_c2", "s10_mm", "s10_mm_v2", "s10_h1_mm")),
            (128, "a", "typ", ("s5", "s9_uni", "s10_n2", "s10_c2", "s10_mm", "s10_mm_v2")),
        ]
        for T, nm, rkind, variants in v8_plan:
            S = sets[nm]
            xd_run = xh2_512 if rkind == "hot2" else xs_dev[T]
            sfx = f"{rkind}_T{T}"
            for v in variants:
                time_chain(f"{v}_{sfx}", v, lambda x, j, fd, v=v, S=S: launch(v, TAGS[j % 4], S, x, fidx=fd),
                           (xd_run, fidx_cache[T]), T=T, set=rkind)
        return

    if suite == "v7":
        from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP

        def _make_live_mixed_v7(T):
            N = T // GROUPS
            lv = torch.ones(T, dtype=torch.float32)
            for gg in range(GROUPS):
                if gg == 2:
                    lv[gg * N:(gg + 1) * N] = 0.0
                else:
                    lv[gg * N + max(1, N - max(2, N // 4)):(gg + 1) * N] = 0.0
            return lv

        # ---- 1. V7 (s9_h1, s9_uni1, s9_uni, s9_uni_v2) 6-regime 4-rank silicon self-tests
        for ci, (Tc, ckind) in enumerate([(128, "mixed"), (512, "mixed"), (512, "hot"), (512, "hot2"),
                                          (512, "fallback"), (512, "none")]):
            beat(f"{label} selftest_v7 T={Tc} {ckind}")
            c_err = None
            m = {}
            try:
                if ckind == "mixed":
                    lv = _make_live_mixed_v7(Tc)
                    xb = X[0, :Tc].clone()
                    xb[lv < 0.5] = float("nan")
                    xb_alt = X[0, :Tc].clone()
                    xb_alt[lv < 0.5] = 1e4
                elif ckind == "none":
                    lv = torch.zeros(Tc, dtype=torch.float32)
                    xb = X[0, :Tc].clone()
                    xb[:] = float("nan")
                    xb_alt = None
                else:
                    lv = torch.ones(Tc, dtype=torch.float32)
                    xb, _ = V2G.crafted_rows(Tc, ckind, gate, es, EL, seed=1500 + Tc + ci, hot2=True)
                    xb_alt = None
                fidx_h = K3.fill_index(lv, GROUPS)
                xd, fd = xb.contiguous().to(dev), fidx_h.to(dev)
                f_s5 = rt.compile(lambda x_, f_: launch("s5", "i0", A, x_, fidx=f_))
                f_h1 = rt.compile(lambda x_, f_: launch("s9_h1", "i0", A, x_, fidx=f_))
                f_h12 = rt.compile(lambda x_, f_: launch("s9_h1_v2", "i0", A, x_, fidx=f_))
                f_u1 = rt.compile(lambda x_, f_: launch("s9_uni1", "i0", A, x_, fidx=f_))
                f_u2 = rt.compile(lambda x_, f_: launch("s9_uni", "i0", A, x_, fidx=f_))
                f_u2v = rt.compile(lambda x_, f_: launch("s9_uni_v2", "i0", A, x_, fidx=f_))
                y5, i5 = [t.cpu() for t in f_s5(xd, fd)]
                yh1, ih1 = [t.cpu() for t in f_h1(xd, fd)]
                yh12, ih12 = [t.cpu() for t in f_h12(xd, fd)]
                yu1, iu1 = [t.cpu() for t in f_u1(xd, fd)]
                yu2, iu2 = [t.cpu() for t in f_u2(xd, fd)]
                yu2_rep, _ = [t.cpu() for t in f_u2(xd, fd)]
                yu2v, iu2v = [t.cpu() for t in f_u2v(xd, fd)]
                m = dict(
                    h1_bits_vs_s5=float(p65.bits_differ(yh1, y5) or (not torch.equal(ih1.long(), i5.long()))),
                    h1_v2_bits=float(p65.bits_differ(yh12, yh1) or (not torch.equal(ih12.long(), ih1.long()))),
                    u1_ids_bad=float(not torch.equal(iu1.long(), i5.long())),
                    u2_ids_bad=float(not torch.equal(iu2.long(), i5.long())),
                    u2_rep_bits=float(p65.bits_differ(yu2, yu2_rep)),
                    u2_v2_bits=float(p65.bits_differ(yu2v, yu2) or (not torch.equal(iu2v.long(), iu2.long()))),
                    u_nonfinite=float((not bool(torch.isfinite(yu1.float()).all()))
                                      or (not bool(torch.isfinite(yu2.float()).all()))),
                    u2_exact_maxabs=(float((yu2.float() - y5.float()).abs().max())
                                     if ckind in ("mixed", "hot", "none") else 0.0),
                    u2_bits_vs_s5=float(p65.bits_differ(yu2, y5)),
                )
                if xb_alt is not None:
                    xd_alt = xb_alt.contiguous().to(dev)
                    yu1_alt = f_u1(xd_alt, fd)[0].cpu()
                    yu2_alt = f_u2(xd_alt, fd)[0].cpu()
                    m["u_garb_bits"] = float(p65.bits_differ(yu1, yu1_alt) + p65.bits_differ(yu2, yu2_alt))
                else:
                    m["u_garb_bits"] = 0.0
                if ckind == "none":
                    m["u_pad_bits"] = 0.0
                    m["u_nolive_nz"] = float((not bool((yu1.float() == 0).all()))
                                             or (not bool((yu2.float() == 0).all())))
                    m["u1_rel_vs_s5"] = 0.0
                    m["u2_rel_vs_s5"] = 0.0
                    m["u2_ref_delta"] = 0.0
                else:
                    src = DP.fill_sources(lv, GROUPS)
                    m["u_pad_bits"] = float(p65.bits_differ(yu1, yu1[src]) + p65.bits_differ(yu2, yu2[src]))
                    m["u_nolive_nz"] = 0.0
                    m["u1_rel_vs_s5"] = float(MF.rel_err(yu1, y5))
                    m["u2_rel_vs_s5"] = float(MF.rel_err(yu2, y5))
                    xf = DP.fill_padded(xb, lv, GROUPS)
                    tw_h, ti_h, _ = M.moe_router_torch_topk_first(xf, gate)
                    ref = V2G.block_reference(xf, tw_h, ti_h, A["host_pack"])
                    rm = V2G.ref_metrics(yu2, y5, ref, lv > 0.5)
                    m["u2_ref_delta"] = float(rm["ref_delta"])
                if ckind in ("hot", "hot2", "fallback"):
                    _, _, du = run_fn(lambda x_, f_: launch("s9_uni_dbg", "i0", A, x_, fidx=f_), xd, fd)
                    sch = K3.schedule(i5.long(), es, EL, hot2=True)
                    m["dbg_bad"] = float((not torch.equal(du[0], du[1])) or (du[0].tolist() != sch["dbg"]))
                    m["h1_trips"] = float(sch["hot1_trips"])
                    m["h2_trips"] = float(sch["hot2_trips"])
                    m["fu_trips"] = float(sch["full_trips"])
                else:
                    m["dbg_bad"] = m["h1_trips"] = m["h2_trips"] = m["fu_trips"] = 0.0
            except Exception as e:  # noqa: BLE001
                c_err = f"{type(e).__name__}: {str(e)[:600]}"
            keys = ("h1_bits_vs_s5", "h1_v2_bits", "u1_ids_bad", "u2_ids_bad", "u2_rep_bits", "u2_v2_bits",
                    "u_nonfinite", "u2_exact_maxabs", "u_garb_bits", "u_pad_bits", "u_nolive_nz", "dbg_bad",
                    "u2_bits_vs_s5", "u1_rel_vs_s5", "u2_rel_vs_s5", "u2_ref_delta",
                    "h1_trips", "h2_trips", "fu_trips")
            vec = torch.tensor([float(m.get(k, float("inf"))) for k in keys] + [1.0 if c_err else 0.0],
                               dtype=torch.float64)
            dist.all_reduce(vec, op=dist.ReduceOp.MAX)
            gm = dict(zip(keys, vec[:-1].tolist()))
            ok = (vec[-1].item() == 0.0
                  and all(gm[k] == 0.0 for k in keys[:12])
                  and gm["u1_rel_vs_s5"] < 1e-2
                  and gm["u2_rel_vs_s5"] < 1e-2
                  and gm["u2_ref_delta"] < 8e-3)
            B.row(name=f"selftest_v7_T{Tc}_{ckind}", part="selftest", ok=ok, rank0_error=c_err, **gm)
            if not ok:
                failures.append(f"v7 T={Tc} {ckind}: {gm} {c_err or ''}")
        if failures:
            raise RuntimeError(f"v2g V7 self-test failed: {failures}")
        gc.collect()

        # ---- 2. V7 4-in-1 chain timing across typ, hot (1-hot straggler), and hot2 (2-hot straggler) at T=512/384/128
        fidx_cache = {T: K3.fill_index(torch.ones(T), GROUPS).to(dev) for T in (128, 384, 512)}
        xh2_dev = {}
        for Th in (384, 512):
            blks = [V2G.crafted_rows(Th, "hot2", gate, es, EL, seed=2100 + Th + j, hot2=True)[0]
                    for j in range(max(KS))]
            xh2_dev[Th] = torch.stack(blks, 0).contiguous().to(dev)

        v7_plan = [
            # T=512 typical + s9_uni front/pe/noloop breakdown
            (512, "a", "typ", ("s5", "s7_v2", "s9_h1", "s9_h1_v2", "s9_uni1", "s9_uni1_v2",
                               "s9_uni", "s9_uni_v2", "s9_uni_front", "s9_uni_pe", "s9_uni_noloop")),
            # T=512 1-hot straggler (47/48 real 32-rank layers!)
            (512, "h", "hot", ("s5", "s7_v2", "s9_h1", "s9_h1_v2", "s9_uni1", "s9_uni1_v2",
                               "s9_uni", "s9_uni_v2")),
            # T=512 2-hot straggler (L15r17/L40r12 regime!)
            (512, "a", "hot2", ("s5", "s7_v2", "s9_h1_v2", "s9_uni1_v2", "s9_uni", "s9_uni_v2")),
            # T=384 (B16 K=2) typ, hot, hot2
            (384, "a", "typ", ("s5", "s7_v2", "s9_h1", "s9_h1_v2", "s9_uni1_v2", "s9_uni", "s9_uni_v2")),
            (384, "h", "hot", ("s5", "s7_v2", "s9_h1", "s9_h1_v2", "s9_uni1_v2", "s9_uni", "s9_uni_v2")),
            (384, "a", "hot2", ("s5", "s7_v2", "s9_h1_v2", "s9_uni", "s9_uni_v2")),
            # T=128 (MTP p2..3) typ
            (128, "a", "typ", ("s5", "s7_v2", "s9_h1", "s9_h1_v2", "s9_uni", "s9_uni_v2")),
        ]
        for T, nm, rkind, variants in v7_plan:
            S = sets[nm]
            xd_run = xh2_dev[T] if rkind == "hot2" else xs_dev[T]
            sfx = f"{rkind}_T{T}"
            for v in variants:
                time_chain(f"{v}_{sfx}", v, lambda x, j, fd, v=v, S=S: launch(v, TAGS[j % 4], S, x, fidx=fd),
                           (xd_run, fidx_cache[T]), T=T, set=rkind)
        return

    if suite == "v6":
        from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP

        def _make_live_mixed_v6(T):
            N = T // GROUPS
            lv = torch.ones(T, dtype=torch.float32)
            for gg in range(GROUPS):
                if gg == 2:
                    lv[gg * N:(gg + 1) * N] = 0.0
                else:
                    lv[gg * N + max(1, N - max(2, N // 4)):(gg + 1) * N] = 0.0
            return lv

        # ---- 1. V6 (s8_1l, s8_m16, s8_m32, s8_m32_v2) silicon self-test on ALL 4 ranks across 6 routing regimes
        for ci, (Tc, ckind) in enumerate([(128, "mixed"), (512, "mixed"), (512, "hot"), (512, "hot2"),
                                          (512, "fallback"), (512, "none")]):
            beat(f"{label} selftest_v6 T={Tc} {ckind}")
            c_err = None
            m = {}
            try:
                if ckind == "mixed":
                    lv = _make_live_mixed_v6(Tc)
                    xb = X[0, :Tc].clone()
                    xb[lv < 0.5] = float("nan")
                    xb_alt = X[0, :Tc].clone()
                    xb_alt[lv < 0.5] = 1e4
                elif ckind == "none":
                    lv = torch.zeros(Tc, dtype=torch.float32)
                    xb = X[0, :Tc].clone()
                    xb[:] = float("nan")
                    xb_alt = None
                else:
                    lv = torch.ones(Tc, dtype=torch.float32)
                    xb, _ = V2G.crafted_rows(Tc, ckind, gate, es, EL, seed=1400 + Tc + ci, hot2=True)
                    xb_alt = None
                fidx_h = K3.fill_index(lv, GROUPS)
                xd, fd = xb.contiguous().to(dev), fidx_h.to(dev)
                f_s5 = rt.compile(lambda x_, f_: launch("s5", "i0", A, x_, fidx=f_))
                f_1l = rt.compile(lambda x_, f_: launch("s8_1l", "i0", A, x_, fidx=f_))
                f_1l2 = rt.compile(lambda x_, f_: launch("s8_1l_v2", "i0", A, x_, fidx=f_))
                f_m16 = rt.compile(lambda x_, f_: launch("s8_m16", "i0", A, x_, fidx=f_))
                f_m32 = rt.compile(lambda x_, f_: launch("s8_m32", "i0", A, x_, fidx=f_))
                f_m322 = rt.compile(lambda x_, f_: launch("s8_m32_v2", "i0", A, x_, fidx=f_))
                y5, i5 = [t.cpu() for t in f_s5(xd, fd)]
                y1l, i1l = [t.cpu() for t in f_1l(xd, fd)]
                y1l2, i1l2 = [t.cpu() for t in f_1l2(xd, fd)]
                y16, i16 = [t.cpu() for t in f_m16(xd, fd)]
                y32, i32 = [t.cpu() for t in f_m32(xd, fd)]
                y32_rep, _ = [t.cpu() for t in f_m32(xd, fd)]
                y322, i322 = [t.cpu() for t in f_m322(xd, fd)]
                m = dict(
                    s8_1l_bits=float(p65.bits_differ(y1l, y5) or (not torch.equal(i1l.long(), i5.long()))),
                    s8_1l_v2_bits=float(p65.bits_differ(y1l2, y1l) or (not torch.equal(i1l2.long(), i1l.long()))),
                    s8_m16_ids_bad=float(not torch.equal(i16.long(), i5.long())),
                    s8_m32_ids_bad=float(not torch.equal(i32.long(), i5.long())),
                    s8_m32_rep_bits=float(p65.bits_differ(y32, y32_rep)),
                    s8_m32_v2_bits=float(p65.bits_differ(y322, y32) or (not torch.equal(i322.long(), i32.long()))),
                    s8_nonfinite=float((not bool(torch.isfinite(y16.float()).all()))
                                       or (not bool(torch.isfinite(y32.float()).all()))),
                )
                if xb_alt is not None:
                    xd_alt = xb_alt.contiguous().to(dev)
                    y16_alt = f_m16(xd_alt, fd)[0].cpu()
                    y32_alt = f_m32(xd_alt, fd)[0].cpu()
                    m["s8_garb_bits"] = float(p65.bits_differ(y16, y16_alt) + p65.bits_differ(y32, y32_alt))
                else:
                    m["s8_garb_bits"] = 0.0
                if ckind == "none":
                    m["s8_pad_rel"] = 0.0
                    m["s8_pad_bits"] = 0.0
                    m["s8_nolive_nz"] = float((not bool((y16.float() == 0).all()))
                                              or (not bool((y32.float() == 0).all())))
                    m["s8_m16_rel_vs_s5"] = 0.0
                    m["s8_m32_rel_vs_s5"] = 0.0
                    m["s8_m32_ref_delta"] = 0.0
                else:
                    src = DP.fill_sources(lv, GROUPS)
                    m["s8_pad_rel"] = float(max(MF.rel_err(y16, y16[src]), MF.rel_err(y32, y32[src])))
                    m["s8_pad_bits"] = float(p65.bits_differ(y16, y16[src]) + p65.bits_differ(y32, y32[src]))
                    m["s8_nolive_nz"] = 0.0
                    m["s8_m16_rel_vs_s5"] = float(MF.rel_err(y16, y5))
                    m["s8_m32_rel_vs_s5"] = float(MF.rel_err(y32, y5))
                    xf = DP.fill_padded(xb, lv, GROUPS)
                    tw_h, ti_h, _ = M.moe_router_torch_topk_first(xf, gate)
                    ref = V2G.block_reference(xf, tw_h, ti_h, A["host_pack"])
                    rm = V2G.ref_metrics(y32, y5, ref, lv > 0.5)
                    m["s8_m32_ref_delta"] = float(rm["ref_delta"])
            except Exception as e:  # noqa: BLE001
                c_err = f"{type(e).__name__}: {str(e)[:600]}"
            keys = ("s8_1l_bits", "s8_1l_v2_bits", "s8_m16_ids_bad", "s8_m32_ids_bad", "s8_m32_rep_bits",
                    "s8_m32_v2_bits", "s8_nonfinite", "s8_garb_bits", "s8_nolive_nz",
                    "s8_pad_rel", "s8_pad_bits", "s8_m16_rel_vs_s5", "s8_m32_rel_vs_s5", "s8_m32_ref_delta")
            vec = torch.tensor([float(m.get(k, float("inf"))) for k in keys] + [1.0 if c_err else 0.0],
                               dtype=torch.float64)
            dist.all_reduce(vec, op=dist.ReduceOp.MAX)
            gm = dict(zip(keys, vec[:-1].tolist()))
            ok = (vec[-1].item() == 0.0
                  and all(gm[k] == 0.0 for k in keys[:9])
                  and gm["s8_pad_rel"] < 2e-3
                  and gm["s8_m16_rel_vs_s5"] < 1.2e-2
                  and gm["s8_m32_rel_vs_s5"] < 1.2e-2
                  and gm["s8_m32_ref_delta"] < 8e-3)
            B.row(name=f"selftest_v6_T{Tc}_{ckind}", part="selftest", ok=ok, rank0_error=c_err, **gm)
            if not ok:
                failures.append(f"v6 T={Tc} {ckind}: {gm} {c_err or ''}")
        if failures:
            raise RuntimeError(f"v2g V6 self-test failed: {failures}")
        gc.collect()

        # ---- 2. Loop-count X-ray + V6 (s8_1l / s8_m16 / s8_m32) 4-in-1 chain timing across served buckets
        fidx_cache = {T: K3.fill_index(torch.ones(T), GROUPS).to(dev) for T in (128, 384, 512)}
        v6_plan = [
            # Loop-count isolation + front/pe/noloop breakdown + full V6 A/B at T=512 (typical)
            (512, "a", ("s5", "s5_front", "s5_pe", "x_pe_noloop", "x_pe_1loop", "x_pe_2loop",
                        "s7_v2", "s8_1l", "s8_1l_v2", "s8_m16", "s8_m16_v2",
                        "s8_m32", "s8_m32_v2", "s8_m32_front", "s8_m32_pe", "s8_m32_noloop")),
            # Hot routing at T=512 (exercises Phase-B overflow loop vs s5 hot1/hot2 vs s8_1l full fallback!)
            (512, "h", ("s5", "s7_v2", "s8_1l", "s8_m16", "s8_m32", "s8_m32_v2")),
            # Other served decode buckets: T=384 (B16 K=2) and T=128 (MTP p2..3)
            (384, "a", ("s5", "s7_v2", "s8_1l", "s8_m16", "s8_m32", "s8_m32_v2")),
            (384, "h", ("s5", "s7_v2", "s8_1l", "s8_m16", "s8_m32", "s8_m32_v2")),
            (128, "a", ("s5", "s7_v2", "s8_m16", "s8_m32", "s8_m32_v2")),
        ]
        for T, nm, variants in v6_plan:
            S = sets[nm]
            sfx = f"{'typ' if nm == 'a' else 'hot'}_T{T}"
            for v in variants:
                time_chain(f"{v}_{sfx}", v, lambda x, j, fd, v=v, S=S: launch(v, TAGS[j % 4], S, x, fidx=fd),
                           (xs_dev[T], fidx_cache[T]), T=T, set=nm)
        return

    if suite == "xray":
        from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP

        def _make_live_mixed_x(T):
            N = T // GROUPS
            lv = torch.ones(T, dtype=torch.float32)
            for gg in range(GROUPS):
                if gg == 2:
                    lv[gg * N:(gg + 1) * N] = 0.0
                else:
                    lv[gg * N + max(1, N - max(2, N // 4)):(gg + 1) * N] = 0.0
            return lv

        # ---- 1. V5 (s7) 100% bitwise-s5 self-test on ALL 4 ranks (T=128, 512: mixed, hot, hot2, fallback, none)
        for ci, (Tc, ckind) in enumerate([(128, "mixed"), (512, "mixed"), (512, "hot"), (512, "hot2"),
                                          (512, "fallback"), (512, "none")]):
            beat(f"{label} selftest_s7 T={Tc} {ckind}")
            c_err = None
            m = {}
            try:
                if ckind == "mixed":
                    lv = _make_live_mixed_x(Tc)
                    xb = X[0, :Tc].clone()
                    xb[lv < 0.5] = float("nan")
                    xb_alt = X[0, :Tc].clone()
                    xb_alt[lv < 0.5] = 1e4
                elif ckind == "none":
                    lv = torch.zeros(Tc, dtype=torch.float32)
                    xb = X[0, :Tc].clone()
                    xb[:] = float("nan")
                    xb_alt = None
                else:
                    lv = torch.ones(Tc, dtype=torch.float32)
                    xb, _ = V2G.crafted_rows(Tc, ckind, gate, es, EL, seed=1300 + Tc + ci, hot2=True)
                    xb_alt = None
                fidx_h = K3.fill_index(lv, GROUPS)
                xd, fd = xb.contiguous().to(dev), fidx_h.to(dev)
                f_s5 = rt.compile(lambda x_, f_: launch("s5", "i0", A, x_, fidx=f_))
                f_s7 = rt.compile(lambda x_, f_: launch("s7", "i0", A, x_, fidx=f_))
                f_s72 = rt.compile(lambda x_, f_: launch("s7_v2", "i0", A, x_, fidx=f_))
                y5, i5 = [t.cpu() for t in f_s5(xd, fd)]
                y7, i7 = [t.cpu() for t in f_s7(xd, fd)]
                y7_rep, _ = [t.cpu() for t in f_s7(xd, fd)]
                y72, i72 = [t.cpu() for t in f_s72(xd, fd)]
                m = dict(
                    s7_bits_vs_s5=float(p65.bits_differ(y7, y5)),
                    s7_ids_bad=float(not torch.equal(i7.long(), i5.long())),
                    s7_rep_bits=float(p65.bits_differ(y7, y7_rep)),
                    s7_v2_bits=float(p65.bits_differ(y72, y7) or (not torch.equal(i72.long(), i7.long()))),
                    s7_nonfinite=float(not bool(torch.isfinite(y7.float()).all())),
                )
                if xb_alt is not None:
                    y7_alt = f_s7(xb_alt.contiguous().to(dev), fd)[0].cpu()
                    m["s7_garb_bits"] = float(p65.bits_differ(y7, y7_alt))
                else:
                    m["s7_garb_bits"] = 0.0
                if ckind == "none":
                    m["s7_pad_bits"] = 0.0
                    m["s7_nolive_nz"] = float(not bool((y7.float() == 0).all()))
                else:
                    src = DP.fill_sources(lv, GROUPS)
                    m["s7_pad_bits"] = float(p65.bits_differ(y7, y7[src]))
                    m["s7_nolive_nz"] = 0.0
                if ckind in ("hot", "hot2", "fallback"):
                    _, _, d7 = run_fn(lambda x_, f_: launch("s7_dbg", "i0", A, x_, fidx=f_), xd, fd)
                    sch = K3.schedule(i5.long(), es, EL, hot2=True)
                    m["dbg_bad"] = float((not torch.equal(d7[0], d7[1])) or (d7[0].tolist() != sch["dbg"]))
                    m["h1_trips"] = float(sch["hot1_trips"])
                    m["h2_trips"] = float(sch["hot2_trips"])
                    m["fu_trips"] = float(sch["full_trips"])
                else:
                    m["dbg_bad"] = m["h1_trips"] = m["h2_trips"] = m["fu_trips"] = 0.0
            except Exception as e:  # noqa: BLE001
                c_err = f"{type(e).__name__}: {str(e)[:600]}"
            keys = ("s7_bits_vs_s5", "s7_ids_bad", "s7_rep_bits", "s7_v2_bits", "s7_nonfinite",
                    "s7_garb_bits", "s7_pad_bits", "s7_nolive_nz", "dbg_bad", "h1_trips", "h2_trips", "fu_trips")
            vec = torch.tensor([float(m.get(k, float("inf"))) for k in keys] + [1.0 if c_err else 0.0],
                               dtype=torch.float64)
            dist.all_reduce(vec, op=dist.ReduceOp.MAX)
            gm = dict(zip(keys, vec[:-1].tolist()))
            ok = (vec[-1].item() == 0.0 and all(gm[k] == 0.0 for k in keys[:9]))
            B.row(name=f"selftest_s7_T{Tc}_{ckind}", part="selftest", ok=ok, rank0_error=c_err, **gm)
            if not ok:
                failures.append(f"s7 T={Tc} {ckind}: {gm} {c_err or ''}")
        if failures:
            raise RuntimeError(f"v2g V5 s7 self-test failed: {failures}")
        gc.collect()

        # ---- 2. X-ray decomposition of s5_front (137.9 us) & s5_pe - s5_front (179.6 us) + V5 (s7*) ladder
        fidx_cache = {T: K3.fill_index(torch.ones(T), GROUPS).to(dev) for T in (128, 384, 512)}
        rt_512 = [M.moe_router_torch_topk_first(X[j, :512], gate)[:2] for j in range(max(KS))]
        tw_512 = torch.stack([b[0] for b in rt_512]).float().to(dev)
        ti_512 = torch.stack([b[1] for b in rt_512]).to(torch.int32).to(dev)

        # Front-end & compute X-ray at T=512 (typical)
        for v in ("s5", "s5_front", "x_front_nofill", "x_front_nosh", "x_front_notopk",
                  "x_front_nohot", "x_front_nocomb", "x_front_nosch",
                  "x_pe_setup", "x_pe_gu", "x_pe_silu", "s5_pe", "x_pe_noloop"):
            time_chain(f"{v}_typ_T512", v, lambda x, j, fd, v=v: launch(v, TAGS[j % 4], A, x, fidx=fd),
                       (xs_dev[512], fidx_cache[512]), T=512, set="a")
        time_chain("x_front_rt_typ_T512", "x_front_rt",
                   lambda x, j, fd, tw_, ti_: launch("x_front_rt", TAGS[j % 4], A, x, fidx=fd,
                                                     routes=(tw_[j], ti_[j])),
                   (xs_dev[512], fidx_cache[512], tw_512, ti_512), T=512, set="a")

        # V5 (s7*) incremental bitwise-s5 ladder at T=512 (typ & hot), T=384 (typ & hot), T=128 (typ)
        for T, nm, variants in (
            (512, "a", ("s7_fe", "s7_sc", "s7_p2", "s7", "s7_v2", "s7_front", "s7_pe")),
            (512, "h", ("s5", "s7_sc", "s7_p2", "s7", "s7_v2")),
            (384, "a", ("s5", "s7")),
            (384, "h", ("s5", "s7")),
            (128, "a", ("s5", "s7")),
        ):
            S = sets[nm]
            sfx = f"{'typ' if nm == 'a' else 'hot'}_T{T}"
            for v in variants:
                time_chain(f"{v}_{sfx}", v, lambda x, j, fd, v=v, S=S: launch(v, TAGS[j % 4], S, x, fidx=fd),
                           (xs_dev[T], fidx_cache[T]), T=T, set=nm)
        return

    if suite == "v4":
        from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP

        def _make_live_mixed(T):
            N = T // GROUPS
            lv = torch.ones(T, dtype=torch.float32)
            for gg in range(GROUPS):
                if gg == 2:
                    lv[gg * N:(gg + 1) * N] = 0.0
                else:
                    lv[gg * N + max(1, N - max(2, N // 4)):(gg + 1) * N] = 0.0
            return lv

        # ---- 1. V4 self-tests on ALL 4 ranks: s6_gu bitwise s5, s6_gu_v2 bitwise s6_gu, s6 (dr_dn) accuracy & v2 match
        v4_cases = [
            (128, "mixed"),
            (512, "mixed"),
            (512, "hot"),
            (512, "hot2"),
            (512, "fallback"),
            (512, "none"),
        ]
        for ci, (Tc, ckind) in enumerate(v4_cases):
            beat(f"{label} selftest_v4 T={Tc} {ckind}")
            c_err = None
            m = {}
            try:
                if ckind == "mixed":
                    lv = _make_live_mixed(Tc)
                    xb = X[0, :Tc].clone()
                    xb[lv < 0.5] = float("nan")
                    xb_alt = X[0, :Tc].clone()
                    xb_alt[lv < 0.5] = 1e4
                elif ckind == "none":
                    lv = torch.zeros(Tc, dtype=torch.float32)
                    xb = X[0, :Tc].clone()
                    xb[:] = float("nan")
                    xb_alt = None
                else:
                    lv = torch.ones(Tc, dtype=torch.float32)
                    xb, _ = V2G.crafted_rows(Tc, ckind, gate, es, EL, seed=1200 + Tc + ci, hot2=True)
                    xb_alt = None
                fidx_h = K3.fill_index(lv, GROUPS)
                xd, fd = xb.contiguous().to(dev), fidx_h.to(dev)
                f_s5 = rt.compile(lambda x_, f_: launch("s5", "i0", A, x_, fidx=f_))
                f_gu = rt.compile(lambda x_, f_: launch("s6_gu", "i0", A, x_, fidx=f_))
                f_gu2 = rt.compile(lambda x_, f_: launch("s6_gu_v2", "i0", A, x_, fidx=f_))
                f_s6 = rt.compile(lambda x_, f_: launch("s6", "i0", A, x_, fidx=f_))
                f_s62 = rt.compile(lambda x_, f_: launch("s6_v2", "i0", A, x_, fidx=f_))
                y5, i5 = [t.cpu() for t in f_s5(xd, fd)]
                ygu, igu = [t.cpu() for t in f_gu(xd, fd)]
                ygu_rep, _ = [t.cpu() for t in f_gu(xd, fd)]
                ygu2, igu2 = [t.cpu() for t in f_gu2(xd, fd)]
                y6, i6 = [t.cpu() for t in f_s6(xd, fd)]
                y6_rep, _ = [t.cpu() for t in f_s6(xd, fd)]
                y62, i62 = [t.cpu() for t in f_s62(xd, fd)]
                m = dict(
                    gu_bits_vs_s5=float(p65.bits_differ(ygu, y5)),
                    gu_ids_bad=float(not torch.equal(igu.long(), i5.long())),
                    gu_rep_bits=float(p65.bits_differ(ygu, ygu_rep)),
                    gu_v2_bits=float(p65.bits_differ(ygu2, ygu) or (not torch.equal(igu2.long(), igu.long()))),
                    s6_ids_bad=float(not torch.equal(i6.long(), i5.long())),
                    s6_rep_bits=float(p65.bits_differ(y6, y6_rep)),
                    s6_v2_bits=float(p65.bits_differ(y62, y6) or (not torch.equal(i62.long(), i6.long()))),
                    s6_nonfinite=float(not bool(torch.isfinite(y6.float()).all())),
                )
                if xb_alt is not None:
                    y6_alt = f_s6(xb_alt.contiguous().to(dev), fd)[0].cpu()
                    m["s6_garb_bits"] = float(p65.bits_differ(y6, y6_alt))
                else:
                    m["s6_garb_bits"] = 0.0
                if ckind == "none":
                    m["s6_pad_bits"] = 0.0
                    m["s6_nolive_nz"] = float(not bool((y6.float() == 0).all()))
                    m["s6_ref_delta"] = 0.0
                    m["s6_rel_vs_s5"] = 0.0
                    m["s6_rel_ref"] = 0.0
                    m["s5_rel_ref"] = 0.0
                else:
                    src = DP.fill_sources(lv, GROUPS)
                    m["s6_pad_bits"] = float(p65.bits_differ(y6, y6[src]))
                    m["s6_nolive_nz"] = 0.0
                    xf = DP.fill_padded(xb, lv, GROUPS)
                    tw_h, ti_h, _ = M.moe_router_torch_topk_first(xf, gate)
                    ref = V2G.block_reference(xf, tw_h, ti_h, A["host_pack"])
                    rm = V2G.ref_metrics(y6, y5, ref, lv > 0.5)
                    m["s6_ref_delta"] = float(rm["ref_delta"])
                    m["s6_rel_vs_s5"] = float(rm["rel_s0"])
                    m["s6_rel_ref"] = float(rm["rel_ref"])
                    m["s5_rel_ref"] = float(rm["rel_ref_s0"])
                if ckind in ("hot", "hot2", "fallback"):
                    _, _, dgu = run_fn(lambda x_, f_: launch("s6_gu_dbg", "i0", A, x_, fidx=f_), xd, fd)
                    sch = K3.schedule(i5.long(), es, EL, hot2=True)
                    m["dbg_bad"] = float((not torch.equal(dgu[0], dgu[1])) or (dgu[0].tolist() != sch["dbg"]))
                    m["h1_trips"] = float(sch["hot1_trips"])
                    m["h2_trips"] = float(sch["hot2_trips"])
                    m["fu_trips"] = float(sch["full_trips"])
                else:
                    m["dbg_bad"] = 0.0
                    m["h1_trips"] = m["h2_trips"] = m["fu_trips"] = 0.0
            except Exception as e:  # noqa: BLE001
                c_err = f"{type(e).__name__}: {str(e)[:600]}"
            keys = ("gu_bits_vs_s5", "gu_ids_bad", "gu_rep_bits", "gu_v2_bits", "s6_ids_bad", "s6_rep_bits",
                    "s6_v2_bits", "s6_nonfinite", "s6_garb_bits", "s6_pad_bits", "s6_nolive_nz", "dbg_bad",
                    "s6_ref_delta", "s6_rel_vs_s5", "s6_rel_ref", "s5_rel_ref", "h1_trips", "h2_trips", "fu_trips")
            vec = torch.tensor([float(m.get(k, float("inf"))) for k in keys] + [1.0 if c_err else 0.0],
                               dtype=torch.float64)
            dist.all_reduce(vec, op=dist.ReduceOp.MAX)
            gm = dict(zip(keys, vec[:-1].tolist()))
            ok = (vec[-1].item() == 0.0
                  and all(gm[k] == 0.0 for k in ("gu_bits_vs_s5", "gu_ids_bad", "gu_rep_bits", "gu_v2_bits",
                                                 "s6_ids_bad", "s6_rep_bits", "s6_v2_bits", "s6_nonfinite",
                                                 "s6_garb_bits", "s6_pad_bits", "s6_nolive_nz", "dbg_bad"))
                  and gm["s6_ref_delta"] < 3.5e-2)
            B.row(name=f"selftest_v4_T{Tc}_{ckind}", part="selftest", ok=ok, rank0_error=c_err, **gm)
            if not ok:
                failures.append(f"v4 T={Tc} {ckind}: {gm} {c_err or ''}")
        if failures:
            raise RuntimeError(f"v2g V4 self-test failed: {failures}")
        gc.collect()

        # ---- 2. V4 stage-breakdown ablations + incremental ladder (4-in-1 chains, rank 0)
        v4_plan = [
            # Stage-breakdown ablations of served s5 at T=512 (typical)
            (512, "a", ("s5", "s5_front", "s5_dma", "s5_pe", "s5_nosh", "s5_v2")),
            # Incremental V4 ladder at T=512 (typical): isolate st_w, v2, ov_sh+dn_flip, fast_sch, dr_dn, and pe floor
            (512, "a", ("s6_stw", "s6_stw_v2", "s6_dma_stw", "s6_dma_stw_v2", "s6_ov", "s6_ov_v2",
                        "s6_gu", "s6_gu_v2", "s6_nofs", "s6_nofs_v2", "s6", "s6_v2", "s6_pe")),
            # Hot routing at T=512
            (512, "h", ("s5", "s6_stw", "s6_ov", "s6_gu", "s6_nofs", "s6", "s6_v2")),
            # Other served decode buckets: T=384 (B16 K=2) and T=128 (MTP p2..3)
            (384, "a", ("s5", "s6_gu", "s6_nofs", "s6", "s6_v2")),
            (384, "h", ("s5", "s6_gu", "s6_nofs", "s6", "s6_v2")),
            (128, "a", ("s5", "s6_gu", "s6", "s6_v2")),
        ]
        fidx_cache = {T: K3.fill_index(torch.ones(T), GROUPS).to(dev) for T in (128, 384, 512)}
        for T, nm, variants in v4_plan:
            S = sets[nm]
            sfx = f"{'typ' if nm == 'a' else 'hot'}_T{T}"
            for v in variants:
                time_chain(f"{v}_{sfx}", v, lambda x, j, fd, v=v, S=S: launch(v, TAGS[j % 4], S, x, fidx=fd),
                           (xs_dev[T], fidx_cache[T]), T=T, set=nm)
        return

    # ---- V3 suite (--suite v3)
    # ---- 1. Full v2g V3 startup self-test on every rank (T=128, 512: random, hot, hot2, fallback, no_live, region)
    beat(f"{label} self_test T=(128, 512)")
    st_err = None
    st_metrics = []
    try:
        st_metrics = V2G.self_test(A["wd"], dev, rows=(128, 512), groups=GROUPS, run_fn=run_fn,
                                   host=A["host_pack"], log=lambda s: print(f"[rank {rank}] {s}", flush=True))
    except Exception as e:  # noqa: BLE001
        st_err = f"{type(e).__name__}: {str(e)[:600]}"
    err_flag = torch.tensor([1.0 if st_err else 0.0], dtype=torch.float64)
    dist.all_reduce(err_flag, op=dist.ReduceOp.MAX)
    ok_st = bool(err_flag.item() == 0.0)
    B.row(name="selftest_v2g_v3", part="selftest", ok=ok_st, rank0_error=st_err, cases=len(st_metrics))
    if not ok_st:
        failures.append(f"v2g_v3 self_test: {st_err}")

    # ---- 2. j148 given-routes check (s5rt_dbg bitwise s4rt_dbg, schedule exact, s5rt_bf16 rel err)
    for nm_, (L, r_) in p86.J148_SETS.items():
        beat(f"{label} self_test j148 {nm_}")
        r_err = None
        m = {}
        try:
            tw, ti = p86.j148_routes(L, r_, 384, es)
            xb = X[0, :384].contiguous()
            a = (xb.to(dev), tw.float().to(dev), ti.to(torch.int32).to(dev))
            y4, _, _ = run_fn(lambda x, tw_, ti_: launch("s4rt_dbg", "i0", A, x, routes=(tw_, ti_)), *a)
            y5, i5, d5 = run_fn(lambda x, tw_, ti_: launch("s5rt_dbg", "i0", A, x, routes=(tw_, ti_)), *a)
            y5b, _ = run_fn(lambda x, tw_, ti_: launch("s5rt_bf16", "i0", A, x, routes=(tw_, ti_)), *a)
            sch = K3.schedule(ti, es, EL, topk_w=tw, hot2=True)
            m = dict(bits_vs_s4=float(p65.bits_differ(y5, y4)),
                     ids_bad=float(not torch.equal(i5.long(), ti.long())),
                     dbg_prog_diff=float(not torch.equal(d5[0], d5[1])),
                     dbg_vs_host=float(d5[0].tolist() != sch["dbg"]),
                     rel_bf16=float(MF.rel_err(y5b, y5)),
                     hot1_trips=float(sch["hot1_trips"]), hot2_trips=float(sch["hot2_trips"]),
                     full_trips=float(sch["full_trips"]))
        except Exception as e:  # noqa: BLE001
            r_err = f"{type(e).__name__}: {str(e)[:600]}"
        keys = ("bits_vs_s4", "ids_bad", "dbg_prog_diff", "dbg_vs_host", "rel_bf16", "hot1_trips", "hot2_trips",
                "full_trips")
        vec = torch.tensor([float(m.get(k, float("inf"))) for k in keys] + [1.0 if r_err else 0.0],
                           dtype=torch.float64)
        dist.all_reduce(vec, op=dist.ReduceOp.MAX)
        gm = dict(zip(keys, vec[:-1].tolist()))
        ok = (vec[-1].item() == 0.0 and gm["bits_vs_s4"] == 0.0 and gm["ids_bad"] == 0.0
              and gm["dbg_prog_diff"] == 0.0 and gm["dbg_vs_host"] == 0.0 and gm["rel_bf16"] < 8e-3)
        B.row(name=f"selftest_j148_{nm_}", part="selftest", ok=ok, rank0_error=r_err, **gm)
        if not ok:
            failures.append(f"j148 {nm_}: {gm} {r_err or ''}")

    if failures:
        raise RuntimeError(f"v2g V3 self-test failed: {failures}")
    gc.collect()

    # ---- 3. Timing (4-in-1 chains, rank 0)
    for T, nms, variants in ((512, ("a", "h"), ("s4", "s5", "s5_f32c")),
                             (384, ("a", "h"), ("s4", "s5")),
                             (128, ("a",), ("s4", "s5"))):
        fidx_d = K3.fill_index(torch.ones(T), GROUPS).to(dev)
        for nm in nms:
            S = sets[nm]
            sfx = f"{'typ' if nm == 'a' else 'hot'}_T{T}"
            for v in variants:
                time_chain(f"{v}_{sfx}", v, lambda x, j, fd, v=v, S=S: launch(v, TAGS[j % 4], S, x, fidx=fd),
                           (xs_dev[T], fidx_d), T=T, set=nm)

    # Given-routes timing at T=384 and T=512 (text, L31r30 1-hot, L15r17 2-hot, plus guaranteed 2-hot at T=512)
    for T in (384, 512):
        routes = {"text": [M.moe_router_torch_topk_first(X[j, :T], gate)[:2] for j in range(max(KS))]}
        for nm_ in ("L31r30", "L40r12", "L15r17"):
            L, r_ = p86.J148_SETS[nm_]
            routes[nm_] = [_routes_for_T(L, r_, T, es, seed=j) for j in range(max(KS))]
        if T == 512:
            g_syn = torch.Generator().manual_seed(512)
            syn = []
            for j in range(max(KS)):
                ids_s = torch.empty((T, 10), dtype=torch.int64)
                for r_i in range(T):
                    far = (es + EL + torch.randperm(E - EL, generator=g_syn)[:8]) % E
                    ids_s[r_i, 0] = es + (0 if r_i < 448 else 4)
                    ids_s[r_i, 1] = es + (2 if r_i < 448 else 6)
                    ids_s[r_i, 2:] = far
                tw_s = torch.softmax(torch.randn(T, 10, generator=g_syn), -1)
                syn.append((tw_s, ids_s))
            routes["hot2_syn"] = syn
        for case, rr in routes.items():
            ti = torch.stack([b[1] for b in rr]).to(torch.int32).to(dev)
            tw = torch.stack([b[0] for b in rr]).float().to(dev)
            sch = K3.schedule(rr[0][1], es, EL, topk_w=rr[0][0], hot2=True)
            for v in ("s4rt", "s5rt", "s5rt_bf16"):
                time_chain(f"{v}_{case}_T{T}", v, lambda x, j, ti_, tw_, v=v: launch(
                    v, TAGS[j % 4], A, x, routes=(tw_[j], ti_[j])), (xs_dev[T], ti, tw), T=T, case=case,
                           sch=sch["dbg"], h1=sch["hot1_trips"], h2=sch["hot2_trips"], fu=sch["full_trips"])


def summarize(out_dir: Path) -> dict:
    p = Path(out_dir) / ROWS_FILE
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []
    S = dict(points={}, selftest=[], errors=[], deltas={})
    for r in rows:
        if r.get("part") == "selftest":
            S["selftest"].append({k: v for k, v in r.items() if k not in ("cores", "time", "group", "world", "chips")})
        if "error" in r:
            S["errors"].append(dict(name=r.get("name"), error=r["error"]))
        if r.get("part") == "time" and "t_ms" in r:
            pl = p65.per_launch(r)
            if pl:
                S["points"][r["name"]] = dict(pl, kind=r.get("kind"), T=r.get("T"))
    S["selftest_ok"] = bool(S["selftest"]) and all(s.get("ok", False) for s in S["selftest"])
    us = {k: v["per_launch_us"] for k, v in S["points"].items()}
    for k in ("typ_T512", "hot_T512", "hot2_T512", "typ_T384", "hot_T384", "hot2_T384", "typ_T128"):
        if f"s4_{k}" in us and f"s5_{k}" in us:
            S["deltas"][f"s4_minus_s5_{k}_us"] = round(us[f"s4_{k}"] - us[f"s5_{k}"], 2)
        for cand in ("s6_stw", "s6_stw_v2", "s6_ov", "s6_ov_v2", "s6_gu", "s6_gu_v2", "s6_nofs", "s6_nofs_v2",
                     "s6", "s6_v2", "s7_fe", "s7_sc", "s7_p2", "s7", "s7_v2",
                     "s8_1l", "s8_1l_v2", "s8_m16", "s8_m16_v2", "s8_m32", "s8_m32_v2",
                     "s9_h1", "s9_h1_v2", "s9_uni1", "s9_uni1_v2", "s9_uni", "s9_uni_v2",
                     "s10_n3", "s10_n2", "s10_n2_v2", "s10_c2", "s10_c2_v2",
                     "s10_mm", "s10_mm_v2", "s10_h1_mm", "s10_h1_mm_v2",
                     "s11_n3_c2", "s11_n3_c2_v2", "s11_p1", "s11_p1_v2",
                     "s11_sc", "s11_sc_v2", "s11", "s11_v2", "s11_sty", "s11_sty_v2",
                     "s11_sc_sty", "s11_sc_sty_v2"):
            if f"s5_{k}" in us and f"{cand}_{k}" in us:
                d_us = us[f"s5_{k}"] - us[f"{cand}_{k}"]
                S["deltas"][f"s5_minus_{cand}_{k}_us"] = round(d_us, 2)
                if k in ("typ_T512", "hot_T512", "hot2_T512"):
                    rk = k.split("_")[0]
                    S["deltas"][f"{cand}_51L_{rk}_save_ms"] = round(d_us * 51.0 / 1000.0, 2)
    # X-ray microsecond breakdown at T=512 (typical)
    def _d(a, b):
        return round(us[a] - us[b], 2) if (a in us and b in us) else None

    for nm_, (a, b) in (
        ("xray_fill_us", ("s5_front_typ_T512", "x_front_nofill_typ_T512")),
        ("xray_shared_us", ("s5_front_typ_T512", "x_front_nosh_typ_T512")),
        ("xray_topk_us", ("s5_front_typ_T512", "x_front_notopk_typ_T512")),
        ("xray_router_all_us", ("x_front_nosh_typ_T512", "x_front_rt_typ_T512")),
        ("xray_sched_hot2_us", ("s5_front_typ_T512", "x_front_nohot_typ_T512")),
        ("xray_sched_total_us", ("x_front_nocomb_typ_T512", "x_front_nosch_typ_T512")),
        ("xray_combine_us", ("s5_front_typ_T512", "x_front_nocomb_typ_T512")),
        ("xray_pe_setup_us", ("x_pe_setup_typ_T512", "s5_front_typ_T512")),
        ("xray_pe_gu_us", ("x_pe_gu_typ_T512", "x_pe_setup_typ_T512")),
        ("xray_pe_silu_hT_us", ("x_pe_silu_typ_T512", "x_pe_gu_typ_T512")),
        ("xray_pe_dn_ysum_us", ("s5_pe_typ_T512", "x_pe_silu_typ_T512")),
        ("xray_pe_1loop_pen_us", ("x_pe_1loop_typ_T512", "x_pe_noloop_typ_T512")),
        ("xray_pe_2loop_pen_us", ("x_pe_2loop_typ_T512", "x_pe_noloop_typ_T512")),
        ("xray_pe_5loop_pen_us", ("s5_pe_typ_T512", "x_pe_noloop_typ_T512")),
        ("s5_front_minus_s7_front_us", ("s5_front_typ_T512", "s7_front_typ_T512")),
        ("s5_pe_minus_s7_pe_us", ("s5_pe_typ_T512", "s7_pe_typ_T512")),
        ("s5_front_minus_s8_m32_front_us", ("s5_front_typ_T512", "s8_m32_front_typ_T512")),
        ("s8_m32_1loop_pen_us", ("s8_m32_pe_typ_T512", "s8_m32_noloop_typ_T512")),
        ("s8_m32_dma_gap_us", ("s8_m32_typ_T512", "s8_m32_pe_typ_T512")),
        ("s8_m32_experts_us", ("s8_m32_typ_T512", "s8_m32_front_typ_T512")),
        ("s9_uni_1loop_pen_us", ("s9_uni_pe_typ_T512", "s9_uni_noloop_typ_T512")),
        ("s9_uni_dma_gap_us", ("s9_uni_typ_T512", "s9_uni_pe_typ_T512")),
        ("s9_uni_experts_us", ("s9_uni_typ_T512", "s9_uni_front_typ_T512")),
        ("xray_f1_quant_us", ("x_f1_quant_typ_T512", "x_f1_base_typ_T512")),
        ("xray_f1_rest_us", ("x_front_nosch_typ_T512", "x_f1_quant_typ_T512")),
        ("s10_n2_worklist_save_us", ("s9_uni_front_typ_T512", "s10_n2_front_typ_T512")),
        ("s10_c2_comb_save_us", ("s10_n2_front_typ_T512", "s10_c2_front_typ_T512")),
        ("s10_mm_front_save_us", ("s10_n2_front_typ_T512", "s10_mm_front_typ_T512")),
        ("s10_n2_1loop_pen_us", ("s10_n2_pe_typ_T512", "s10_n2_noloop_typ_T512")),
        ("s10_n2_nslot_save_us", ("s10_n3_typ_T512", "s10_n2_typ_T512")),
        ("s10_mm_1loop_pen_us", ("s10_mm_pe_typ_T512", "s10_mm_noloop_typ_T512")),
        ("s10_mm_dma_gap_us", ("s10_mm_typ_T512", "s10_mm_pe_typ_T512")),
        ("v9_nslot3_save_typ_us", ("s10_c2_v2_typ_T512", "s11_n3_c2_v2_typ_T512")),
        ("v9_nslot3_save_hot_us", ("s10_c2_v2_hot_T512", "s11_n3_c2_v2_hot_T512")),
        ("v9_p1_front_save_us", ("s11_n3_c2_front_typ_T512", "s11_p1_front_typ_T512")),
        ("v9_p1_total_save_us", ("s11_n3_c2_v2_typ_T512", "s11_p1_v2_typ_T512")),
        ("v9_sch_front_save_us", ("s11_p1_front_typ_T512", "s11_sc_front_typ_T512")),
        ("v9_sch_total_save_us", ("s11_p1_v2_typ_T512", "s11_sc_v2_typ_T512")),
        ("v9_loop_front_save_us", ("s11_sc_front_typ_T512", "s11_front_typ_T512")),
        ("v9_loop_total_save_us", ("s11_sc_v2_typ_T512", "s11_v2_typ_T512")),
        ("v9_stio_front_save_us", ("s11_front_typ_T512", "s11_sty_front_typ_T512")),
        ("v9_stio_total_save_us", ("s11_v2_typ_T512", "s11_sty_v2_typ_T512")),
        ("s11_1loop_pen_us", ("s11_pe_typ_T512", "s11_noloop_typ_T512")),
        ("s11_dma_gap_us", ("s11_typ_T512", "s11_pe_typ_T512")),
        ("s9_uni_minus_s11_v2_typ_T512_us", ("s9_uni_typ_T512", "s11_v2_typ_T512")),
        ("s9_uni_minus_s11_v2_hot_T512_us", ("s9_uni_hot_T512", "s11_v2_hot_T512")),
        ("s9_uni_minus_s11_sc_sty_v2_typ_T512_us", ("s9_uni_typ_T512", "s11_sc_sty_v2_typ_T512")),
        ("s9_uni_minus_s11_sc_sty_v2_hot_T512_us", ("s9_uni_hot_T512", "s11_sc_sty_v2_hot_T512")),
        ("s11_sty_v2_minus_s11_sc_sty_v2_typ_T512_us", ("s11_sty_v2_typ_T512", "s11_sc_sty_v2_typ_T512")),
        ("s11_sty_v2_minus_s11_sc_sty_v2_hot_T512_us", ("s11_sty_v2_hot_T512", "s11_sc_sty_v2_hot_T512")),
    ):
        val = _d(a, b)
        if val is not None:
            S["deltas"][nm_] = val
    if "xray_router_all_us" in S["deltas"] and "xray_topk_us" in S["deltas"]:
        S["deltas"]["xray_router_gemm_us"] = round(
            S["deltas"]["xray_router_all_us"] - S["deltas"]["xray_topk_us"], 2)
    if "s5_typ_T512" in us:
        for ab in ("s5_front", "s5_dma", "s5_pe", "s5_nosh", "s5_v2", "s6_dma_stw", "s6_dma_stw_v2", "s6_pe"):
            if f"{ab}_typ_T512" in us:
                S["deltas"][f"s5_minus_{ab}_T512_us"] = round(us["s5_typ_T512"] - us[f"{ab}_typ_T512"], 2)
        if "s5_dma_typ_T512" in us and "s6_dma_stw_v2_typ_T512" in us:
            S["deltas"]["dma_stw_v2_save_T512_us"] = round(
                us["s5_dma_typ_T512"] - us["s6_dma_stw_v2_typ_T512"], 2)
        if "s5_pe_typ_T512" in us and "s6_pe_typ_T512" in us:
            S["deltas"]["pe_s6_save_T512_us"] = round(us["s5_pe_typ_T512"] - us["s6_pe_typ_T512"], 2)
    for k in ("typ_T512", "hot_T512"):
        if f"s5_f32c_{k}" in us and f"s5_{k}" in us:
            S["deltas"][f"bf16_ctab_save_{k}_us"] = round(us[f"s5_f32c_{k}"] - us[f"s5_{k}"], 2)
    for T in (384, 512):
        for case in ("text", "L31r30", "L40r12", "L15r17", "hot2_syn"):
            a, b = f"s4rt_{case}_T{T}", f"s5rt_bf16_{case}_T{T}"
            if a in us and b in us:
                S["deltas"][f"s4rt_minus_s5rt_bf16_{case}_T{T}_us"] = round(us[a] - us[b], 2)
    return S


def print_summary(S: dict) -> None:
    print(f"== bench_v2g_v3: self-tests ok {S.get('selftest_ok')}", flush=True)
    for st in S.get("selftest", []):
        print(f"   selftest {st.get('name', '?'):28s} ok={st.get('ok')} "
              f"{json.dumps({k: v for k, v in st.items() if k not in ('name', 'part', 'ok')}, default=str)}",
              flush=True)
    for k, v in S["points"].items():
        print(f"   {k:28s} {v['per_launch_us']:8.1f} us/launch (t4/4)   t1 {v.get('t1_us', float('nan')):8.1f}",
              flush=True)
    print(f"   deltas: {json.dumps(S.get('deltas'))}", flush=True)
    for e in S["errors"]:
        print(f"   ERROR {e}", flush=True)
    print("V2G_V3_SUMMARY " + json.dumps(S, default=str)[:16000], flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=("v9_ship", "v9", "v8", "v7", "v6", "xray", "v4", "v3"), default="v9_ship")
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--model-dir", default=os.environ.get("QWEN_MODEL_DIR", "/model"))
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--stall", type=float, default=600.0)
    ap.add_argument("--deadline", type=float, default=1800.0)
    ap.add_argument("--exec-timeout", type=int, default=60)
    ap.add_argument("--summarize", default=None)
    a = ap.parse_args()
    if a.summarize:
        print_summary(summarize(Path(a.summarize)))
        return 0
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import text_proxy_rows

    os.environ["NEURON_RT_EXEC_TIMEOUT"] = str(a.exec_timeout)
    out = common.out_dir()
    cores = common.job_cores(len(EP_RANKS))
    x_path = Path(common.fresh_tmp("v2g_v3_x_")) / "x.pt"
    torch.save(text_proxy_rows(a.model_dir, N_BLOCKS * T_MAX).view(N_BLOCKS, T_MAX, H).contiguous(), x_path)
    hb = Path(common.fresh_tmp("hb_v2g_v3_"))
    pack = dict(hb=str(hb), out=str(out / ROWS_FILE), iters=a.iters, repeats=a.repeats, warm=a.warm,
                label=f"v2g_{a.suite}", suite=a.suite, cores=cores, x_path=str(x_path),
                model_dir=a.model_dir, layer=a.layer)
    t = time.time()
    rc = common.spawn_watched(rank_main, cores, pack, hb, a.stall, "v2g_v3", deadline_s=a.deadline)
    print(f"[v2g_v3] rc={rc} after {time.time() - t:.0f} s", flush=True)
    S = summarize(out)
    (out / "v2g_v3_summary.json").write_text(json.dumps(S, indent=1, default=str))
    print_summary(S)
    print(f"V2G_V3_EXIT {rc}", flush=True)
    return rc


if __name__ == "__main__":
    common.main_guard(main)
