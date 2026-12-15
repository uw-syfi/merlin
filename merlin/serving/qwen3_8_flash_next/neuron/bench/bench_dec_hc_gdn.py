"""Standalone 1-core Trainium2 silicon micro-benchmark, correctness gate & phase-ablation X-ray for:
  1. HC V2/V3 (`hc_nki.py`, pure BF16):
     - Variants: `v2` (legacy strided layout), `v3_st` (contiguous layout + static DMA + ping-pong),
       `v3_st_sp` (contiguous + Static+Sync dual-queue, ZERO ScalarE HWDGE!), `v3_hw3` (wd Static+Sync, up 3-queue).
     - Phase ablations at N=64: `dma_st`, `dma_st_sp`, `dma_no_w1`, `compute_only`, `no_up`.
  2. GDN Decode (`gdn_layer_nki.py`, pure BF16 weights, TP4 HK=4 HV=12, BF16 SSM, FP32 conv, 100% "hkv"):
     - Variants: `d2h5_mb8_s1` (j450 244.12 us baseline),
       `d2h5_mb8_s1_early` (2x8 + mb=0 SSM/PD/conv overlapped behind WI[0..3] during in_proj),
       `d2h6_mb4` (4x4 double-buffered micro-batching + mb0 mid_wi + mb+1 entry prefetch + WO after final commit; bit-exact!),
       `d2h6_mb4_s1` (4x4 double-buffered + SPLIT=1 BF16 fold outer product).
     - Shapes: `16:4,12:4,8:4`.
     - Ablations at B=16, L=4: `d2h5_mb8_s1_early:no_ssm_dma`, `d2h6_mb4:no_ssm_dma`, `d2h6_mb4_s1:no_ssm_dma`.

Uses ONLY `runtime.device_bench` (NRT system profile — NEVER `NEURON_RT_ENABLE_DGE_NOTIFICATIONS=1`).

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_dec_hc_gdn --families hc,gdn --iters 30
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch


def _synth_hc_weights(H: int = 2560, final: bool = False, seed: int = 0) -> dict:
    from merlin.serving.qwen3_8_flash_next.neuron.ops import hyperconnection as hcn

    g = torch.Generator().manual_seed(seed)
    D = hcn.HC * H
    w = {
        "norm": torch.randn(D, generator=g) * 0.1,
        "down": torch.randn(hcn.RANK, D, generator=g) * 0.02,
        "up": torch.randn(D, hcn.RANK, generator=g) * 0.02,
        "inject": None if final else torch.randn(hcn.HC, D, generator=g) * 0.02,
    }
    return hcn.shard_hc_weights({k: (v.bfloat16() if v is not None else None) for k, v in w.items()})


def _synth_gdn_rank_weights(H: int = 2560, hk: int = 4, hv: int = 12, seed: int = 0) -> tuple[dict, object]:
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G

    g = torch.Generator().manual_seed(seed)
    d = 128
    C = (2 * hk + hv) * d

    def rn(*s, sc):
        return (torch.randn(*s, generator=g) * sc).bfloat16()

    w = {
        "qkv": rn(C, H, sc=H ** -0.5),
        "z": rn(hv * d, H, sc=H ** -0.5),
        "b": rn(hv, H, sc=H ** -0.5),
        "a": rn(hv, H, sc=H ** -0.5),
        "conv": rn(C, 4, sc=0.3),
        "A_log": torch.log(torch.rand(hv, generator=g) * 15 + 1),
        "dt_bias": torch.randn(hv, generator=g) * 0.5,
        "norm": (1 + 0.1 * torch.randn(d, generator=g)).bfloat16(),
        "out": rn(H, hv * d, sc=(hv * d) ** -0.5),
    }
    return w, G.GDNDims(hidden=H, hk=hk, hv=hv, dk=d, dv=d)


def _emit(out_path: Path | None, row: dict):
    line = json.dumps(row, default=str)
    print("ROW " + line, flush=True)
    if out_path is not None:
        with open(out_path, "a") as f:
            f.write(line + "\n")


def bench_hc(dev, rows: tuple[int, ...], variants: tuple[str, ...], ablates: tuple[str, ...],
             iters: int, out_path: Path | None):
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import head, hyperconnection as hcn

    H = 2560
    D = hcn.HC * H
    # 1. Self-tests on every BF16 HC variant
    for var in variants:
        res = hcn.nki_self_test(dev, H, rows=(2, 16, 64, 128), fp8_w=False, variant=var)
        _emit(out_path, dict(family="hc", op="self_test", variant=var,
                             max_rel=max(res.values()), n_outputs=len(res), ok=True))

    # 2. Variant timing (pure BF16)
    w_host = _synth_hc_weights(H=H, final=False, seed=42)
    g = torch.Generator().manual_seed(99)
    wd_by_lay = {}
    for var in variants:
        lay = "v2" if var == "v2" else "v3"
        if lay not in wd_by_lay:
            wd_by_lay[lay] = hcn.to_device(hcn.prep_nki(w_host, head.lnc(), fp8_w=False, layout=lay), dev)
        wd = wd_by_lay[lay]
        t_cm = {}
        for N in rows:
            x = (torch.randn(N, D, generator=g) * 0.5).bfloat16().to(dev)
            y = (torch.randn(N, H, generator=g) * 0.5).bfloat16().to(dev)
            ij = torch.randn(N, hcn.HC, generator=g).bfloat16().to(dev)

            def fn_cm(s, y_, i_, wd=wd, var=var):
                return hcn.hc_combine_mix_nki(s, y_, i_, wd, variant=var)

            def fn_mx(s, wd=wd, var=var):
                return hcn.hc_mix_nki(s, wd, variant=var)

            c_cm = rt.compile(fn_cm)
            c_mx = rt.compile(fn_mx)
            st_cm = rt.device_bench(c_cm, x, y, ij, iters=iters)
            st_mx = rt.device_bench(c_mx, x, iters=iters)
            tm_cm = rt.bench(c_cm, x, y, ij, iters=iters)
            cm_us = st_cm["total_median_ms"] * 1000.0
            mx_us = st_mx["total_median_ms"] * 1000.0
            t_cm[N] = cm_us
            _emit(out_path, dict(family="hc", variant=var, N=N,
                                 combine_mix_us=round(cm_us, 2), mix_us=round(mx_us, 2),
                                 p90_cm_us=round(st_cm["p90_ms"] * 1000.0, 2),
                                 pipe_cm_us=round(tm_cm.pipelined_ms * 1000.0, 2)))
        if 64 in t_cm and 16 in t_cm:
            step_ms = (97 * t_cm[64] + 14 * t_cm[16]) / 1000.0
            _emit(out_path, dict(family="hc", op="step_projection", variant=var,
                                 n64_us=round(t_cm[64], 2), n16_us=round(t_cm[16], 2),
                                 step_111_ms=round(step_ms, 3)))

    # 3. Phase ablations at N=64 (on V3 contiguous weights)
    if ablates:
        wd_v3 = wd_by_lay.get("v3") or hcn.to_device(hcn.prep_nki(w_host, head.lnc(), fp8_w=False, layout="v3"), dev)
        N = 64
        x = (torch.randn(N, D, generator=g) * 0.5).bfloat16().to(dev)
        y = (torch.randn(N, H, generator=g) * 0.5).bfloat16().to(dev)
        ij = torch.randn(N, hcn.HC, generator=g).bfloat16().to(dev)
        for ab in ablates:
            def fn_ab(s, y_, i_, ab=ab):
                return hcn.hc_combine_mix_nki(s, y_, i_, wd_v3, ablate=ab)

            c_ab = rt.compile(fn_ab)
            st_ab = rt.device_bench(c_ab, x, y, ij, iters=iters)
            _emit(out_path, dict(family="hc", op="ablate", ablate=ab, N=N,
                                 dev_us=round(st_ab["total_median_ms"] * 1000.0, 2),
                                 p90_us=round(st_ab["p90_ms"] * 1000.0, 2)))


def bench_gdn(dev, batches: tuple[tuple[int, int], ...], variants: tuple[str, ...],
              ablates: tuple[str, ...], iters: int, out_path: Path | None):
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer as GL

    w_host, dims = _synth_gdn_rank_weights(H=2560, hk=4, hv=12, seed=4646)
    arms = []
    for v in variants:
        if v.endswith("_fp8"):
            arms.append((v[:-4], True, v))
        else:
            arms.append((v, False, v))

    # 1. Self-tests on B=16, L=4, BF16 SSM, FP32 conv
    for var, fp8_w, label in arms:
        r = GL.core_self_test(w_host, dims, dev, B=16, L=4, steps=4, conv_dtype=torch.float32,
                              ssm_dtype=torch.bfloat16, variant=var, fp8_w=fp8_w)
        _emit(out_path, dict(family="gdn", op="self_test", arm=label, variant=var, layout=GL.ssm_layout(var),
                             fp8_w=fp8_w, B=16, L=4, max_rel_y=max(r["rel_y"]),
                             max_rel_ssm=max(r["rel_ssm"] + [r["rel_ssm_last"]]),
                             max_rel_fold=max(r["rel_fold"]), window_exact=all(r["window_exact"]), ok=True))

    # 2. Variant timing across B:L shapes (pure BF16 weights unless _fp8 requested)
    wk_cache = {}
    t_arm = {label: {} for _, _, label in arms}
    for B, L in batches:
        S = 2 + B
        g = torch.Generator().manual_seed(700 + 31 * B + L)
        cv, ss_hkv, pd = GL.new_core_pools(S, dims, L, "cpu", torch.float32, 2, ssm_dtype=torch.bfloat16)
        cv.copy_(torch.randn(cv.shape, generator=g).bfloat16().float())
        ss_hkv.copy_((torch.randn(ss_hkv.shape, generator=g) * 0.05).bfloat16())
        pd.normal_(generator=g).mul_(0.1)
        PW = GL.pend_width(dims, L, 2)
        pv = pd.view(S, 2, 128, PW)
        pv[:, :, :, (2 + 6) * L:] = (pv[:, :, 0:1, (2 + 6) * L:].abs() * 0.3 + 0.6).expand(-1, -1, 128, -1)
        ss_pkhv = GL.relayout_ssm(ss_hkv, dims, "hkv", "pkhv")
        slots = torch.arange(1, B + 1)
        slots[B - 1] = 0
        acc = torch.tensor([(1 + b) % (L + 1) for b in range(B)])
        idx = [t.to(dev) for t in GL.core_indices(slots, acc, L, S)]
        x = torch.randn(B, L, dims.hidden, generator=g).bfloat16().to(dev)

        for var, fp8_w, label in arms:
            if fp8_w not in wk_cache:
                wk_cache[fp8_w] = {k: v.to(dev) for k, v in GL.prep_core_weights(w_host, dims, 2, fp8_w=fp8_w).items()}
            wk = wk_cache[fp8_w]
            ss_src = ss_pkhv if GL.ssm_layout(var) == "pkhv" else ss_hkv
            pools = [t.clone().to(dev) for t in (cv, ss_src, pd)]

            def fn(x_, c_, s_, p_, sl_, crd_, cwr_, sel_, wk=wk, var=var):
                return GL.gdn_core(x_, wk, c_, s_, p_, sl_, crd_, cwr_, sel_, variant=var).contiguous()

            c_fn = rt.compile(fn)
            st = rt.device_bench(c_fn, x, *pools, *idx, iters=iters)
            tm = rt.bench(c_fn, x, *pools, *idx, iters=iters)
            us = st["total_median_ms"] * 1000.0
            t_arm[label][(B, L)] = us
            _emit(out_path, dict(family="gdn", arm=label, variant=var, layout=GL.ssm_layout(var), fp8_w=fp8_w,
                                 B=B, L=L, N=B * L, dev_us=round(us, 2), p90_us=round(st["p90_ms"] * 1000.0, 2),
                                 pipe_us=round(tm.pipelined_ms * 1000.0, 2), step_36L_ms=round(36 * us / 1000.0, 3)))

    for _, _, label in arms:
        m = t_arm[label]
        if (16, 4) in m and (12, 4) in m:
            slope_12_16 = (m[(16, 4)] - m[(12, 4)]) / 4.0
            fixed = m[(16, 4)] - 16 * slope_12_16
            row = dict(family="gdn", op="slope_summary", arm=label,
                       b16_us=round(m[(16, 4)], 2), b12_us=round(m[(12, 4)], 2),
                       us_per_seq_12_16=round(slope_12_16, 2), fixed_us=round(fixed, 2),
                       b16_36L_ms=round(36 * m[(16, 4)] / 1000.0, 3))
            if (8, 4) in m:
                row["b8_us"] = round(m[(8, 4)], 2)
                row["us_per_seq_8_12"] = round((m[(12, 4)] - m[(8, 4)]) / 4.0, 2)
                row["us_per_seq_8_16"] = round((m[(16, 4)] - m[(8, 4)]) / 8.0, 2)
            _emit(out_path, row)

    # 3. Phase ablations & DMA floors at B=16, L=4, BF16 SSM
    if ablates:
        B, L = 16, 4
        S = 2 + B
        g = torch.Generator().manual_seed(999)
        cv, ss_hkv, pd = GL.new_core_pools(S, dims, L, "cpu", torch.float32, 2, ssm_dtype=torch.bfloat16)
        cv.copy_(torch.randn(cv.shape, generator=g).bfloat16().float())
        ss_hkv.copy_((torch.randn(ss_hkv.shape, generator=g) * 0.05).bfloat16())
        pd.normal_(generator=g).mul_(0.1)
        PW = GL.pend_width(dims, L, 2)
        pv = pd.view(S, 2, 128, PW)
        pv[:, :, :, (2 + 6) * L:] = (pv[:, :, 0:1, (2 + 6) * L:].abs() * 0.3 + 0.6).expand(-1, -1, 128, -1)
        ss_pkhv = GL.relayout_ssm(ss_hkv, dims, "hkv", "pkhv")
        slots = torch.arange(1, B + 1)
        slots[B - 1] = 0
        acc = torch.tensor([(1 + b) % (L + 1) for b in range(B)])
        idx = [t.to(dev) for t in GL.core_indices(slots, acc, L, S)]
        x = torch.randn(B, L, dims.hidden, generator=g).bfloat16().to(dev)
        wk = wk_cache.get(False) or {k: v.to(dev) for k, v in GL.prep_core_weights(w_host, dims, 2, fp8_w=False).items()}

        for spec in ablates:
            if spec.startswith("floor:"):
                var = spec.split(":", 1)[1]
                ss_src = ss_pkhv if GL.ssm_layout(var) == "pkhv" else ss_hkv
                pools = [t.clone().to(dev) for t in (cv, ss_src, pd)]

                def fn_fl(x_, c_, s_, p_, sl_, crd_, cwr_, sel_, var=var):
                    return GL.gdn_core(x_, wk, c_, s_, p_, sl_, crd_, cwr_, sel_, variant=var, floor=True).contiguous()

                c_fl = rt.compile(fn_fl)
                st = rt.device_bench(c_fl, x, *pools, *idx, iters=iters)
                _emit(out_path, dict(family="gdn", op="ablate", spec=spec, layout=GL.ssm_layout(var),
                                     B=B, L=L, dev_us=round(st["total_median_ms"] * 1000.0, 2),
                                     p90_us=round(st["p90_ms"] * 1000.0, 2)))
            else:
                var, ab = spec.split(":", 1)
                ss_src = ss_pkhv if GL.ssm_layout(var) == "pkhv" else ss_hkv
                pools = [t.clone().to(dev) for t in (cv, ss_src, pd)]

                def fn_ab(x_, c_, s_, p_, sl_, crd_, cwr_, sel_, var=var, ab=ab):
                    return GL.gdn_core(x_, wk, c_, s_, p_, sl_, crd_, cwr_, sel_, variant=var, ablate=ab).contiguous()

                c_ab = rt.compile(fn_ab)
                st = rt.device_bench(c_ab, x, *pools, *idx, iters=iters)
                _emit(out_path, dict(family="gdn", op="ablate", spec=spec, layout=GL.ssm_layout(var),
                                     B=B, L=L, dev_us=round(st["total_median_ms"] * 1000.0, 2),
                                     p90_us=round(st["p90_ms"] * 1000.0, 2)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--families", default="hc,gdn", help="comma-separated: hc,gdn")
    ap.add_argument("--hc-rows", default="16,48,64,96,128")
    ap.add_argument("--hc-variants", default="v2,v3_st,v3_st_sp,v3_hw3")
    ap.add_argument("--hc-ablate", default="dma_st,dma_st_sp,dma_no_w1,compute_only,no_up")
    ap.add_argument("--gdn-shapes", default="16:4,12:4,8:4", help="comma-separated B:L pairs")
    ap.add_argument("--gdn-arms", default="d2h5_mb8_s1,d2h5_mb8_s1_early,d2h6_mb4,d2h6_mb4_s1")
    ap.add_argument("--gdn-ablate",
                    default="d2h5_mb8_s1_early:no_ssm_dma,d2h6_mb4:no_ssm_dma,d2h6_mb4_s1:no_ssm_dma")
    ap.add_argument("--iters", type=int, default=30)
    a = ap.parse_args(argv)

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    out_dir = Path(os.environ.get("VIBESYS_ARTIFACTS_DIR") or "bench_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dec_hc_gdn.jsonl"
    dev = rt.device(0)
    fams = {s.strip() for s in a.families.split(",") if s.strip()}
    if "hc" in fams:
        rows = tuple(int(x) for x in a.hc_rows.split(",") if x.strip())
        hc_vars = tuple(s.strip() for s in a.hc_variants.split(",") if s.strip())
        hc_abs = tuple(s.strip() for s in a.hc_ablate.split(",") if s.strip())
        bench_hc(dev, rows, hc_vars, hc_abs, a.iters, out_path)
    if "gdn" in fams:
        batches = tuple(tuple(int(p) for p in s.split(":")) for s in a.gdn_shapes.split(",") if s.strip())
        variants = tuple(s.strip() for s in a.gdn_arms.split(",") if s.strip())
        gdn_abs = tuple(s.strip() for s in a.gdn_ablate.split(",") if s.strip())
        bench_gdn(dev, batches, variants, gdn_abs, a.iters, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
