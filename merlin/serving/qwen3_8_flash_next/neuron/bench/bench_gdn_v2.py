"""1-core Trainium2 X-ray + A/B benchmark for GDN Decode V2 (`d2h7_*` vs `d2h5_mb8_s1`).

Strict contract (`CONTRACT-agentx.md:109-113`):
  - Pure BF16 weights (`WI = 21.09 MB`, `WO = 7.86 MB`, ZERO FP8 weights!)
  - BF16 SSM pool (`12.58 MB` R+W), FP32 conv pool (`1.64 MB` R+W), FP32 pend pool (`1.84 MB` R+W)
  - Total HBM traffic per layer at TP4 `B=16, L=4` (`N=64, H=2560, HK=4, HV=12`): `46.0 MB` (`23.0 MB`/NC)

Measures on 1 LNC2 core (36 GDN layers/step):
  1. S1 exact accuracy & `D1 == D2` determinism gate (`d2h5_mb8_s1` + all 5 `d2h7_*` arms)
  2. Section A: 6-ablation phase X-ray of `d2h5_mb8_s1` (`no_in_proj`, `no_ssm_dma`, `no_commit`,
     `no_conv_recur`, `no_sin`, `no_out_proj`) -> exact µs attribution of every phase
  3. Section B: 6-geometry DMA floor table (`d2h2`, `d2h4_stw`, `d2h3`, `d2h3_stw`, `d2p`, `d2p_stw`)
  4. Section C: Progressive V2 A/B (`d2h5_mb8_s1`, `d2h7_stw`, `d2h7_rsqrt`, `d2h7_pipe`, `d2h7_nopool`,
     `d2h7_pkhv`) — BOTH `standalone_us` AND cold-HBM chained `in_block_us = (T(chain) - T(1)) / (chain - 1)`
     using distinct per-layer weight dicts, distinct pool tuples, distinct B03 tags (`g0,g1,g2,c1`), and
     live `x_j = x + TINY * y_{j-1}` coupling (zero CSE, zero consumed-pools violation, zero B03 collision!)

Usage (1 core on Trainium2):
    NEURON_RT_VISIBLE_CORES=0 NEURON_LOGICAL_NC_CONFIG=2 \\
      python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_gdn_v2 \\
      --B 16 --L 4 --chain 4 --iters 30 --warm 5

CPU dry-run rehearsal (`nki.simulate`, compact `H=256, HK=2, HV=6, B=8, L=4`):
    PYTHONPATH=/home/ec2-user/merlin.worktrees/agy-dec-proj /home/ec2-user/sim/.venv/bin/python \\
      -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_gdn_v2 --dry-cpu
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

os.environ.pop("NEURON_RT_ENABLE_DGE_NOTIFICATIONS", None)

import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer as GL

TINY = 2.0 ** -100  # live data coupling: x_j = x + TINY * y_{j-1} (exact BF16 values preserved, zero CSE)
CHAIN_TAGS = ("g0", "g1", "g2", "c1", "g0b", "g1b", "g2b", "c2")  # prebuilt distinct B03 tags
V20_ARMS = ("d2h5_mb8_s1", "d2h7_stw", "d2h7_rsqrt", "d2h7_pipe", "d2h7_nopool", "d2h7_pkhv")
V21_ARMS = ("d2h5_mb8_s1", "d2h8_base", "d2h8_commit_ovl", "d2h8_recur_opt", "d2h8_wo_st", "d2h8_full", "d2h8_hw3")
V22_ARMS = ("d2h5_mb8_s1", "d2h8_commit_ovl", "d2h9_fast_conv", "d2h9_mb8_tpipe", "d2h9_ring8", "d2h9_full")
SUITES = {
    "v22": V22_ARMS,
    "v21": V21_ARMS,
    "v20": V20_ARMS,
    "all": tuple(dict.fromkeys(V22_ARMS + V21_ARMS + V20_ARMS)),
}
ABLATES = ("no_in_proj", "no_ssm_dma", "no_commit", "no_conv_recur", "no_sin", "no_out_proj")
FLOORS = ("d2h2", "d2h4_stw", "d2h3", "d2h3_stw", "d2p", "d2p_stw")
GDN_LAYERS = 36  # Qwen3.8-Flash-Next GDN layers per decode verify step


def _total_hbm_bytes(dims: G.GDNDims, B: int, L: int, ssm_bytes: int = 2, conv_bytes: int = 4, nprog: int = 2) -> int:
    """Exact pure-BF16 HBM bytes (R + W) per LNC2 core for 1 GDN decode layer."""
    D = 128
    H, hk, hv = dims.hidden, dims.hk, dims.hv
    kp, hp = hk // nprog, hv // nprog
    ntl = 2 * kp + hp
    wp = (ntl + hp) * D + 2 * hp
    ho = H // nprog
    pw = (kp + 2 * hp) * L
    N = B * L
    wi = nprog * D * (H // D) * wp * 2
    wo = nprog * D * hv * ho * 2
    ssm_rw = 2 * B * hv * D * D * ssm_bytes
    pend_rw = 2 * B * nprog * D * pw * 4
    conv_rw = B * (3 + 3 + L) * dims.conv_dim * conv_bytes
    act = (nprog * N * H + N * H) * 2 + nprog * D * (ntl * 4 + 1 + 2 * hv) * 4 + B * (L + 1) * 4
    return wi + wo + ssm_rw + pend_rw + conv_rw + act


def _random_gdn_weights(seed: int, dims: G.GDNDims) -> dict:
    g = torch.Generator().manual_seed(seed)
    H, C, hv, d = dims.hidden, dims.conv_dim, dims.hv, dims.dv
    rn = lambda *s, sc: (torch.randn(*s, generator=g) * sc).bfloat16()  # noqa: E731
    return {
        "qkv": rn(C, H, sc=H ** -0.5),
        "z": rn(hv * d, H, sc=H ** -0.5),
        "b": rn(hv, H, sc=H ** -0.5),
        "a": rn(hv, H, sc=H ** -0.5),
        "conv": rn(C, 4, sc=0.3),
        "A_log": torch.log(torch.rand(hv, generator=g) * 15.0 + 1.0),
        "dt_bias": torch.randn(hv, generator=g) * 0.5,
        "norm": (1.0 + 0.1 * torch.randn(d, generator=g)).bfloat16(),
        "out": rn(H, hv * d, sc=(hv * d) ** -0.5),
    }


def _install_sim_kernels():
    import ml_dtypes
    import nki
    import numpy as np

    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer_nki as K

    def to_np(t: torch.Tensor):
        t = t.contiguous()
        if t.dtype == torch.bfloat16:
            return t.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        return t.numpy()

    def from_np(a):
        a = np.asarray(a)
        if a.dtype == ml_dtypes.bfloat16:
            return torch.from_numpy(a.view(np.uint16).copy()).view(torch.bfloat16)
        return torch.from_numpy(np.ascontiguousarray(a))

    class SimKernel:
        def __init__(self, fn):
            self.sim = nki.simulate(nki.jit(fn))

        def __getitem__(self, grid):
            def call(*args):
                np_args = [to_np(a) for a in args]
                out = self.sim[grid](*np_args)
                for idx in (3, 4, 5):
                    args[idx].copy_(from_np(np_args[idx]))
                return from_np(out)
            return call

    cache = {}

    def sim_core_kernel(variant="g1", floor=False, tag="", fp8_w=False, ablate=None):
        assert not fp8_w
        key = (variant, floor, tag, ablate)
        if key not in cache:
            if floor:
                fn = K.FLOOR_KERNELS[variant]
            elif ablate:
                fn = K.make_core_kernel(variant, tag=tag, fp8_w=False, ablate=ablate)
            else:
                fn = K.CORE_KERNELS[variant] if not tag else K.make_core_kernel(variant, tag=tag, fp8_w=False)
            cache[key] = SimKernel(fn)
        return cache[key]

    GL.core_kernel = sim_core_kernel


def _bench_one(rt, fn, args, iters: int, warm: int, dry: bool) -> dict:
    """Compile `fn` first, then run `rt.device_bench` and immediately remove its temp `prof_dir`."""
    if dry:
        for _ in range(min(warm, 1)):
            fn(*args)
        t0 = time.perf_counter()
        n = min(iters, 2)
        for _ in range(n):
            fn(*args)
        us = (time.perf_counter() - t0) * 1e6 / n
        return {"median_us": round(us, 2), "p90_us": round(us, 2), "launches": 0, "dry": True}
    cfn = rt.compile(fn)
    res = rt.device_bench(cfn, *args, iters=iters, warm=warm)
    pdir = res.get("prof_dir")
    if pdir:
        shutil.rmtree(pdir, ignore_errors=True)
    launches = list(res["neffs"].values())
    return {
        "median_us": round(res["total_median_ms"] * 1e3, 2),
        "p90_us": round(res["p90_ms"] * 1e3, 2),
        "launches": len(launches),
    }


def _make_single_fn(variant: str, wk: dict, floor: bool = False, ablate: str | None = None, tag: str = ""):
    def _fn(x, conv, ssm, pend, sl, crd, cwr, sel):
        return GL.gdn_core(x, wk, conv, ssm, pend, sl, crd, cwr, sel,
                           variant=variant, floor=floor, tag=tag, ablate=ablate).contiguous()

    sfx = f"fl_{variant}" if floor else (f"{variant}_ab_{ablate}" if ablate else f"{variant}_1")
    _fn.__name__ = _fn.__qualname__ = f"bench_gdn_{sfx}"
    return _fn


def _make_chain_fn(variant: str, wks: list[dict], chain: int):
    """Chain `chain` distinct GDN layers (distinct weights, distinct pools, distinct B03 tags, live TINY coupling)."""
    assert 1 <= chain <= len(CHAIN_TAGS) and len(wks) == chain
    tags = CHAIN_TAGS[:chain]

    def _fn(x, sl, crd, cwr, sel, *flat_pools):
        y = None
        for j in range(chain):
            cv, ss, pd = flat_pools[3 * j], flat_pools[3 * j + 1], flat_pools[3 * j + 2]
            xc = x if y is None else (x + y * TINY).to(x.dtype)
            y = GL.gdn_core(xc, wks[j], cv, ss, pd, sl, crd, cwr, sel, variant=variant, tag=tags[j])
        return y.contiguous()

    _fn.__name__ = _fn.__qualname__ = f"bench_gdn_{variant}_ch{chain}"
    return _fn


def _run_s1_gate(rt, dims: G.GDNDims, w_host: dict, dev, B: int, L: int, conv_dt, ssm_dt, arms, dry: bool) -> dict:
    """Full 4-step MTP self-test + vs-baseline parity + D1==D2 determinism gate for every arm."""
    run = (lambda fn, *a: fn(*a).cpu()) if dry else None
    out = {}
    S = 2 + B
    wk_cpu = GL.prep_core_weights(w_host, dims, nprog=2, fp8_w=False)
    wk_dev = {k: v.to(dev) for k, v in wk_cpu.items()}
    g = torch.Generator().manual_seed(919)
    cv0, ss0_f32, pd0, slots, acc = GL._random_core_state(dims, B, L, S, conv_dt, g)
    ss0 = ss0_f32.to(ssm_dt)
    x = torch.randn(B * L, dims.hidden, generator=g).bfloat16()
    idx_dev = [t.to(dev) for t in GL.core_indices(slots, acc, L, S)]

    def _exec_once(variant: str, cv_in, ss_in, pd_in):
        cv_d, ss_d, pd_d = cv_in.clone().to(dev), ss_in.clone().to(dev), pd_in.clone().to(dev)
        fn = _make_single_fn(variant, wk_dev, tag="")
        if dry:
            y = fn(x.to(dev), cv_d, ss_d, pd_d, *idx_dev).cpu()
        else:
            y = rt.compile(fn)(x.to(dev), cv_d, ss_d, pd_d, *idx_dev).cpu()
        return y, cv_d.cpu(), ss_d.cpu(), pd_d.cpu()

    y_ref, cv_ref, ss_ref, _ = _exec_once("d2h5_mb8_s1", cv0, ss0, pd0)
    used = set(int(s) for s in slots.reshape(-1))
    W6 = GL.NTAP + L

    for v in arms:
        st = GL.core_self_test(
            w_host, dims, dev, B=B, L=L, steps=4, conv_dtype=conv_dt, pad=True, reuse=True,
            run=run, variant=v, ssm_dtype=ssm_dt, fp8_w=False, log=lambda _: None,
        )
        lay = GL.ssm_layout(v)
        ss_v0 = GL.relayout_ssm(ss0, dims, "hkv", lay)
        y1, cv1, ss1, _ = _exec_once(v, cv0, ss_v0, pd0)

        # D2 with garbage in unused slots
        cv_g, ss_g, pd_g = cv0.clone(), ss_v0.clone(), pd0.clone()
        for s in range(S):
            if s not in used:
                cv_g[s * W6:(s + 1) * W6].fill_(77.25)
                ss_g[s].fill_(-13.5)
                pd_g[s].fill_(19.0)
        y2, cv2, ss2, _ = _exec_once(v, cv_g, ss_g, pd_g)

        ss1_hkv = GL.relayout_ssm(ss1, dims, lay, "hkv")
        rel_y_base = float((y1.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-30))
        rel_ssm_base = float((ss1_hkv.float() - ss_ref.float()).norm() / ss_ref.float().norm().clamp_min(1e-30))
        dd_y = bool(torch.equal(y1.view(torch.int16), y2.view(torch.int16)))
        dd_ssm = all(bool(torch.equal(ss1[s].view(torch.int16), ss2[s].view(torch.int16))) for s in used)
        dd_conv = all(bool(torch.equal(cv1[s * W6:(s + 1) * W6], cv2[s * W6:(s + 1) * W6])) for s in used)
        ok = (
            all(st["window_exact"]) and all(st["untouched"]) and all(st["finite"])
            and dd_y and dd_ssm and dd_conv and rel_y_base < 1e-3 and rel_ssm_base < 1e-3
        )
        out[v] = {
            "ok": ok,
            "max_rel_y_torch": round(max(st["rel_y"]), 6),
            "max_rel_fold": round(max(st["rel_fold"]), 6),
            "rel_y_vs_base": round(rel_y_base, 6),
            "rel_ssm_vs_base": round(rel_ssm_base, 6),
            "conv_eq_base": bool(torch.equal(cv1, cv_ref)),
            "dd_equal": bool(dd_y and dd_ssm and dd_conv),
        }
        status = "PASS" if ok else "FAIL"
        print(f"  S1 {v:14s}: {status} | vs_torch={out[v]['max_rel_y_torch']:.3e} "
              f"fold={out[v]['max_rel_fold']:.3e} vs_base={rel_y_base:.2e} "
              f"ssm_base={rel_ssm_base:.2e} conv_eq={out[v]['conv_eq_base']} dd={out[v]['dd_equal']}", flush=True)
        if not ok:
            raise RuntimeError(f"S1 gate failed for {v}: {out[v]}")
    return out


def main():
    ap = argparse.ArgumentParser(description="1-core Trainium2 X-ray + A/B for GDN Decode V2 (pure BF16)")
    ap.add_argument("--B", type=int, default=0, help="Batch size (default 16 on device, 8 on --dry-cpu)")
    ap.add_argument("--L", type=int, default=4, help="Verify tokens per request (default 4 = MTP k=3)")
    ap.add_argument("--tp", type=int, default=4, help="TP rank degree (default 4 -> HK=4, HV=12)")
    ap.add_argument("--ssm-dtype", default="bf16", choices=("bf16", "fp32"))
    ap.add_argument("--conv-dtype", default="fp32", choices=("fp32", "bf16"))
    ap.add_argument("--chain", type=int, default=4, help="Cold-HBM chain length for in_block_us (default 4)")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--suite", default="v22", choices=tuple(SUITES), help="Arm suite (default v22: d2h9_*)")
    ap.add_argument("--arms", default="", help="Optional comma-separated arm override")
    ap.add_argument("--ablate-variant", default="d2h8_commit_ovl",
                    help="Variant to run 6-ablation phase X-ray on (default d2h8_commit_ovl; empty skips)")
    ap.add_argument("--skip-s1", action="store_true")
    ap.add_argument("--skip-ablates", action="store_true")
    ap.add_argument("--skip-floors", action="store_true")
    ap.add_argument("--skip-chain", action="store_true")
    ap.add_argument("--quick", action="store_true", help="Shorter iters=15, warm=3, skip chain")
    ap.add_argument("--dry-cpu", action="store_true", help="CPU rehearsal via nki.simulate")
    ap.add_argument("--out", default="", help="Optional JSON summary path")
    args = ap.parse_args()

    if args.quick:
        args.iters = min(args.iters, 15)
        args.warm = min(args.warm, 3)
        args.skip_chain = True

    B = args.B if args.B > 0 else (8 if args.dry_cpu else 16)
    L = args.L
    arms = [s.strip() for s in args.arms.split(",") if s.strip()] if args.arms else list(SUITES[args.suite])
    ssm_dt = torch.bfloat16 if args.ssm_dtype == "bf16" else torch.float32
    conv_dt = torch.float32 if args.conv_dtype == "fp32" else torch.bfloat16

    if args.dry_cpu:
        _install_sim_kernels()
        rt = None
        dev = torch.device("cpu")
        dims = G.GDNDims(hidden=256, hk=2, hv=6, dk=128, dv=128, kconv=4)
        chain_k = min(args.chain, 2)
    else:
        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

        dev = rt.device(0)
        dims = G.gdn_dims(tp=args.tp)
        chain_k = args.chain

    tot_bytes = _total_hbm_bytes(dims, B, L, ssm_bytes=2 if ssm_dt == torch.bfloat16 else 4,
                                 conv_bytes=4 if conv_dt == torch.float32 else 2)
    tot_mb = tot_bytes / 1e6
    print(f"=== GDN Decode V2 Bench (B={B}, L={L}, N={B * L}, H={dims.hidden}, HK={dims.hk}, HV={dims.hv}, "
          f"ssm={args.ssm_dtype}, conv={args.conv_dtype}, w=bf16, HBM={tot_mb:.2f} MB/L, "
          f"floor@633GB/s={tot_mb / 633.5 * 1e3:.1f} us) ===", flush=True)

    # Distinct per-layer weights & pools for cold-HBM chaining (no consumed-pools violation)
    n_sets = max(1, chain_k if not args.skip_chain else 1)
    w_hosts = [_random_gdn_weights(1000 + j, dims) for j in range(n_sets)]
    wks = [{k: v.to(dev) for k, v in GL.prep_core_weights(wh, dims, nprog=2, fp8_w=False).items()} for wh in w_hosts]

    S = 2 + B
    g = torch.Generator().manual_seed(2025)
    x_dev = torch.randn(B * L, dims.hidden, generator=g).bfloat16().to(dev)
    base_pools = []
    slots_ref, acc_ref = None, None
    for j in range(n_sets):
        cv, ss_f32, pd, sl, ac = GL._random_core_state(dims, B, L, S, conv_dt, g)
        base_pools.append((cv, ss_f32.to(ssm_dt), pd))
        if slots_ref is None:
            slots_ref, acc_ref = sl, ac
    idx_dev = [t.to(dev) for t in GL.core_indices(slots_ref, acc_ref, L, S)]

    def _pools_for(lay: str, k: int):
        out_p = []
        for j in range(k):
            cv, ss, pd = base_pools[j]
            ss_l = GL.relayout_ssm(ss, dims, "hkv", lay)
            out_p.extend([cv.clone().to(dev), ss_l.to(dev), pd.clone().to(dev)])
        return out_p

    summary: dict = {
        "config": {"B": B, "L": L, "H": dims.hidden, "hk": dims.hk, "hv": dims.hv,
                   "ssm": args.ssm_dtype, "conv": args.conv_dtype, "hbm_mb": round(tot_mb, 3),
                   "chain": chain_k, "dry": args.dry_cpu},
        "s1": {}, "ablates": {}, "floors": {}, "arms": {},
    }

    # ---- 1. S1 Gate
    if not args.skip_s1:
        print("\n[1/4] S1 Exact Parity + D1==D2 Gate:", flush=True)
        summary["s1"] = _run_s1_gate(rt, dims, w_hosts[0], dev, B, L, conv_dt, ssm_dt, arms, args.dry_cpu)

    # ---- 2. Section A: 6-Ablation X-Ray
    if not args.skip_ablates and args.ablate_variant:
        ab_var = args.ablate_variant
        ab_lay = GL.ssm_layout(ab_var)
        print(f"\n[2/4] Section A: 6-Ablation Phase X-Ray (`{ab_var}`, standalone us):", flush=True)
        p0 = _pools_for(ab_lay, 1)
        base_r = _bench_one(rt, _make_single_fn(ab_var, wks[0]), (x_dev, *p0, *idx_dev),
                            args.iters, args.warm, args.dry_cpu)
        base_us = base_r["median_us"]
        summary["ablates"]["variant"] = ab_var
        summary["ablates"]["full"] = base_r
        print(f"  {f'full ({ab_var})':24s}: {base_us:7.2f} us  (p90={base_r['p90_us']:7.2f})", flush=True)
        for ab in ABLATES:
            p_ab = _pools_for(ab_lay, 1)
            r = _bench_one(rt, _make_single_fn(ab_var, wks[0], ablate=ab), (x_dev, *p_ab, *idx_dev),
                           args.iters, args.warm, args.dry_cpu)
            delta = base_us - r["median_us"]
            r["delta_us"] = round(delta, 2)
            r["delta_36L_ms"] = round(delta * GDN_LAYERS / 1e3, 3)
            summary["ablates"][ab] = r
            print(f"  {ab:24s}: {r['median_us']:7.2f} us  | phase cost = {delta:+7.2f} us/L  "
                  f"({r['delta_36L_ms']:+6.2f} ms/36L)", flush=True)

    # ---- 3. Section B: 6-Geometry DMA Floor Table
    if not args.skip_floors:
        print("\n[3/4] Section B: Pure-BF16 DMA Floor Table (46.0 MB/L, standalone us):", flush=True)
        for fl in FLOORS:
            lay = GL.ssm_layout(fl)
            p_fl = _pools_for(lay, 1)
            r = _bench_one(rt, _make_single_fn(fl, wks[0], floor=True), (x_dev, *p_fl, *idx_dev),
                           args.iters, args.warm, args.dry_cpu)
            gbps = tot_mb / max(r["median_us"], 1e-3) * 1e3
            r["eff_gbps"] = round(gbps, 1)
            r["layout"] = lay
            summary["floors"][fl] = r
            print(f"  floor {fl:12s} ({lay:4s}): {r['median_us']:7.2f} us  (p90={r['p90_us']:7.2f})  "
                  f"eff={gbps:6.1f} GB/s", flush=True)

    # ---- 4. Section C: V2 Arms (standalone + cold-HBM chained in_block_us)
    print(f"\n[4/4] Section C: GDN V2 Progressive A/B (standalone + chain={chain_k} cold-HBM in_block_us):", flush=True)
    print(f"  {'Arm':14s} {'Lay':4s} | {'1-call us':>9s} {'in_blk us':>9s} {'Eff GB/s':>8s} | "
          f"{'d_1call':>8s} {'d_inblk':>8s} {'36L ms':>8s}", flush=True)
    print("  " + "-" * 78, flush=True)
    ref_1 = None
    ref_ib = None
    for v in arms:
        lay = GL.ssm_layout(v)
        p1 = _pools_for(lay, 1)
        r1 = _bench_one(rt, _make_chain_fn(v, wks[:1], 1), (x_dev, *idx_dev, *p1),
                        args.iters, args.warm, args.dry_cpu)
        t1 = r1["median_us"]
        ib_us = t1
        ch_r = None
        if (not args.skip_chain) and chain_k > 1:
            pk = _pools_for(lay, chain_k)
            ch_r = _bench_one(rt, _make_chain_fn(v, wks[:chain_k], chain_k), (x_dev, *idx_dev, *pk),
                              args.iters, args.warm, args.dry_cpu)
            ib_us = (ch_r["median_us"] - t1) / (chain_k - 1)
        if ref_1 is None:
            ref_1 = t1
            ref_ib = ib_us
        gbps = tot_mb / max(ib_us, 1e-3) * 1e3
        d1 = t1 - ref_1
        dib = ib_us - ref_ib
        d36 = dib * GDN_LAYERS / 1e3
        summary["arms"][v] = {
            "layout": lay,
            "standalone_us": round(t1, 2),
            "standalone_p90_us": r1["p90_us"],
            "chain_total_us": ch_r["median_us"] if ch_r else None,
            "in_block_us": round(ib_us, 2),
            "eff_gbps": round(gbps, 1),
            "delta_standalone_us": round(d1, 2),
            "delta_in_block_us": round(dib, 2),
            "delta_36L_ms": round(d36, 3),
        }
        ib_str = f"{ib_us:9.2f}" if ch_r else f"{'(skip)':>9s}"
        print(f"  {v:14s} {lay:4s} | {t1:9.2f} {ib_str} {gbps:8.1f} | "
              f"{d1:+8.2f} {dib:+8.2f} {d36:+7.2f}ms", flush=True)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2))
        print(f"\nWrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
