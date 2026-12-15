"""Standalone 1-core Trainium2 `rt.device_bench` A/B + exact parity self-test for fused LNC2 BF16
`lm_head_argmax` and `lm_head_local_topk` (`lm_head_nki.py` + `lm_head.py`).

Strict contract (`CONTRACT-agentx.md:109-113`): pure BF16 `lm_head` weights (`V_l=62080, H=2560 -> 317.85 MB`/rank).

Compares across `N in {16, 48, 64, 96}` (default `V_l=62080, H=2560`):
  Argmax arms:
    - `xla_flin_argmax_torch`   XLA `F.linear(x, w)` + `head.argmax_local_torch`
    - `xla_flin_argmax_nki`     current `head.py` default: `F.linear(x, w)` + 4x `nkilib.cascaded_max`
    - `xla_matmul_wt_argmax`    XLA `torch.matmul(x, w_t)` + `head.argmax_local_torch`
    - `nki_argmax_direct`       fused LNC2 NKI direct `w [V_l, H]` (zero weight layout change)
    - `nki_argmax_wt_v512`      fused LNC2 NKI `w_t [H, V_l]`, `V_TILE=512`, static `dge_mode=none`
    - `nki_argmax_wt_v1024`     fused LNC2 NKI `w_t [H, V_l]`, `V_TILE=1024`, static `dge_mode=none`
    - `nki_argmax_wt_v2048`     fused LNC2 NKI `w_t [H, V_l]`, `V_TILE=2048`, static `dge_mode=none`
    - `nki_argmax_wt_v2048_hw`  fused LNC2 NKI `w_t [H, V_l]`, `V_TILE=2048`, dual-queue HWDGE (`sync`/`scalar`)
    - `nki_argmax_wt_v2048_mix` fused LNC2 NKI `w_t [H, V_l]`, `V_TILE=2048`, 3-queue (`none`/`sync`/`scalar`)
  Local top-k arms (sampled main decode, `sample_k > 0`):
    - `xla_flin_topk_k20` / `nki_topk_wt_k20`
    - `xla_flin_topk_k64` / `nki_topk_wt_k64` / `nki_topk_wt_k64_mix`

Usage (1 core on Trainium2):
    NEURON_RT_VISIBLE_CORES=0 NEURON_LOGICAL_NC_CONFIG=2 \\
      python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_lm_head_nki \\
      --rows 16,48,64,96 --iters 20 --warm 5

CPU dry-run rehearsal (`nki.simulate`, uses compact `V_l=4736, H=256` unless overridden):
    PYTHONPATH=/home/ec2-user/merlin.worktrees/agy-dec-proj /home/ec2-user/sim/.venv/bin/python \\
      -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_lm_head_nki \\
      --dry-cpu --rows 16,64
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.pop("NEURON_RT_ENABLE_DGE_NOTIFICATIONS", None)

import torch
import torch.nn.functional as F

from merlin.serving.qwen3_8_flash_next.neuron.ops import head as Hd
from merlin.serving.qwen3_8_flash_next.neuron.ops import lm_head as LM
from merlin.serving.qwen3_8_flash_next.neuron.ops import sampling as S


def _install_sim_kernels():
    import ml_dtypes
    import nki
    import numpy as np

    from merlin.serving.qwen3_8_flash_next.neuron.ops import lm_head_nki as LMK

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

    class Sim:
        def __init__(self, fn):
            self.sim = nki.simulate(nki.jit(fn))

        def __getitem__(self, grid):
            def call(*args):
                out = self.sim[grid](*[to_np(a) for a in args])
                return tuple(from_np(o) for o in out) if isinstance(out, (tuple, list)) else from_np(out)
            return call

    LM._KERNELS = {name: Sim(getattr(LMK, name)) for name in LM.ENTRIES}


def _time_1c(rt, fn, args, iters: int, warm: int, dry: bool) -> dict:
    if dry:
        for _ in range(min(warm, 1)):
            fn(*args)
        t0 = time.perf_counter()
        n = min(iters, 2)
        for _ in range(n):
            fn(*args)
        us = (time.perf_counter() - t0) * 1e6 / n
        return {"median_us": round(us, 2), "p90_us": round(us, 2), "launches": 0, "dry": True}
    res = rt.device_bench(fn, *args, iters=iters, warm=warm)
    launches = list(res["neffs"].values())
    return {
        "median_us": round(res["total_median_ms"] * 1e3, 2),
        "p90_us": round(res["p90_ms"] * 1e3, 2),
        "launches": len(launches),
        "per_launch_us": [round(x["median_ms"] * 1e3, 2) for x in launches],
    }


def _build_arms(include_direct: bool, include_nki_cmax: bool, include_topk: bool, nprog: int):
    """Return ordered list of `(name, kind, weight_key, fn)` with distinct `__qualname__` (B03)."""
    arms = []

    def xla_flin_argmax_torch(x, w, vs):
        return Hd.argmax_local_torch(F.linear(x, w), vs)

    arms.append(("xla_flin_argmax_torch", "argmax", "w", xla_flin_argmax_torch))

    if include_nki_cmax:
        def xla_flin_argmax_nki(x, w, vs):
            return Hd.argmax_local_nki(F.linear(x, w), vs)

        arms.append(("xla_flin_argmax_nki", "argmax", "w", xla_flin_argmax_nki))

    def xla_matmul_wt_argmax(x, wt, vs):
        return Hd.argmax_local_torch(torch.matmul(x, wt), vs)

    arms.append(("xla_matmul_wt_argmax", "argmax", "wt", xla_matmul_wt_argmax))

    if include_direct:
        def nki_argmax_direct(x, w, vs):
            return LM.lm_head_argmax_nki(x, w, vs, variant="direct", w_is_transposed=False, nprog=nprog)

        arms.append(("nki_argmax_direct", "argmax", "w", nki_argmax_direct))

    for var in ("wt_v512", "wt_v1024", "wt_v2048", "wt_v2048_hw", "wt_v2048_mix"):
        def _mk(v=var):
            def _fn(x, wt, vs):
                return LM.lm_head_argmax_nki(x, wt, vs, variant=v, w_is_transposed=True, nprog=nprog)
            _fn.__qualname__ = f"bench_nki_argmax_{v}"
            return _fn

        arms.append((f"nki_argmax_{var}", "argmax", "wt", _mk()))

    if include_topk:
        for k in (20, 64):
            def _mk_xla_k(kk=k):
                def _fn(x, w, vs):
                    return S.local_topk(F.linear(x, w), kk, vs)
                _fn.__qualname__ = f"bench_xla_flin_topk_k{kk}"
                return _fn

            arms.append((f"xla_flin_topk_k{k}", f"topk_k{k}", "w", _mk_xla_k()))

            def _mk_nki_k(kk=k, v="wt_v2048"):
                def _fn(x, wt, vs):
                    return LM.lm_head_local_topk_nki(x, wt, kk, vs, variant=v, nprog=nprog)
                _fn.__qualname__ = f"bench_nki_topk_k{kk}_{v}"
                return _fn

            arms.append((f"nki_topk_wt_k{k}", f"topk_k{k}", "wt", _mk_nki_k()))
            if k == 64:
                arms.append(("nki_topk_wt_k64_mix", "topk_k64", "wt", _mk_nki_k(64, "wt_v2048_mix")))

    return arms


def main():
    ap = argparse.ArgumentParser(description="1-core Trainium2 A/B for fused LNC2 BF16 lm_head NKI kernels")
    ap.add_argument("--rows", default="16,48,64,96", help="Comma-separated N row counts")
    ap.add_argument("--vl", type=int, default=0, help="Vocab shard rows V_l (default 62080 on device, 4736 --dry-cpu)")
    ap.add_argument("--hidden", type=int, default=0, help="Hidden size H (default 2560 on device, 256 --dry-cpu)")
    ap.add_argument("--vocab-start", type=int, default=62080, help="vocab_start offset for parity checks")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--skip-direct", action="store_true", help="Skip direct [V_l, H] NKI arm (faster compile)")
    ap.add_argument("--skip-topk", action="store_true", help="Skip local_topk arms")
    ap.add_argument("--dry-cpu", action="store_true", help="CPU rehearsal via nki.simulate")
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    rows_list = [int(s) for s in args.rows.split(",") if s.strip()]
    V_l = args.vl if args.vl > 0 else (4736 if args.dry_cpu else 62080)
    H = args.hidden if args.hidden > 0 else (256 if args.dry_cpu else 2560)
    nprog = LM.lnc()

    if args.dry_cpu:
        _install_sim_kernels()
        rt = None
        dev = torch.device("cpu")
        run_once = lambda fn, *a: fn(*a)
    else:
        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
        dev = rt.device(0)
        _compiled = {}

        def run_once(fn, *a):
            c = _compiled.get(id(fn))
            if c is None:
                c = rt.compile(fn)
                _compiled[id(fn)] = c
            return c(*a)

    weight_mb = V_l * H * 2 / 1e6
    print(f"=== bench_lm_head_nki (V_l={V_l}, H={H}, pure BF16={weight_mb:.2f} MB, LNC={nprog}, dry={args.dry_cpu}) ===")

    # 1. Mandatory parity self-test (random + planted intra-tile/cross-tile/cross-core ties + local_topk).
    # Use st_n = rows_list[0] (default 16) so the compiled NEFFs are immediately reused by the timed benchmark!
    test_vars = ("wt_v2048", "wt_v2048_hw", "wt_v2048_mix", "wt_v1024", "wt_v512")
    if not args.skip_direct:
        test_vars = test_vars + ("direct",)
    st_n = rows_list[0] if rows_list else 16
    rep = LM.lm_head_self_test(
        run_once, device=dev, V_l=V_l, H=H, N=st_n, k=20,
        vocab_start=args.vocab_start, variants=test_vars, nprog=nprog,
    )
    print(f"\n[Self-Test V_l={V_l}, H={H}, N={st_n}, vocab_start={args.vocab_start}] ok={rep['ok']}")
    for var, r in rep["argmax"].items():
        t = rep["ties"][var]
        print(f"  argmax {var:13s}: rel={r['rel_err']:.2e} max_abs={r['max_abs']:.2e} "
              f"agree={r['argmax_agree']:.4f} ties_exact={t['exact_ties']} ok={r['ok'] and t['ok']}")
    for kname, r in rep["local_topk"].items():
        print(f"  topk   {kname:13s}: rel={r['rel_err']:.2e} top1={r['exact_top1']} "
              f"set_match={r['set_match']} ok={r['ok']}")
    assert rep["ok"], f"lm_head_self_test FAILED: {rep}"

    # 2. Prepare shared pure-BF16 weights once (V_l * H * 2 B = 317.85 MB at TP4)
    g = torch.Generator().manual_seed(7)
    w_cpu = (torch.randn(V_l, H, generator=g) * 0.05).to(torch.bfloat16).contiguous()
    wt_cpu = LM.prepare_weight_t(w_cpu)
    vs_cpu = torch.tensor([args.vocab_start], dtype=torch.int32)
    w_dev = w_cpu.to(dev)
    wt_dev = wt_cpu.to(dev)
    vs_dev = vs_cpu.to(dev)

    arms = _build_arms(
        include_direct=not args.skip_direct,
        include_nki_cmax=not args.dry_cpu,
        include_topk=not args.skip_topk,
        nprog=nprog,
    )

    results = {"meta": {"V_l": V_l, "H": H, "weight_mb": round(weight_mb, 2), "lnc": nprog, "dry": args.dry_cpu},
               "self_test": rep, "timings": {}}

    for N in rows_list:
        x_cpu = (torch.randn(N, H, generator=g) * 0.3).to(torch.bfloat16).contiguous()
        x_dev = x_cpu.to(dev)
        row_res = {}
        print(f"\n--- N = {N} (weight = {weight_mb:.2f} MB) ---")
        print(f"  {'Arm':26s} | {'Med us':>8s} | {'P90 us':>8s} | {'BW GB/s':>8s} | {'Delta':>9s} | {'Launches':>8s}")
        print("  " + "-" * 80)

        base_us = {}
        for name, kind, wkey, fn in arms:
            w_arg = w_dev if wkey == "w" else wt_dev
            t = _time_1c(rt, fn if args.dry_cpu else rt.compile(fn), (x_dev, w_arg, vs_dev), args.iters, args.warm, args.dry_cpu)
            med = t["median_us"]
            bw = (V_l * H * 2 / 1e3) / max(med, 1e-6)  # GB/s (bytes / ns == MB / ms == KB / us)
            t["bw_gbs"] = round(bw, 1)
            row_res[name] = t
            if name == "xla_flin_argmax_nki" or (kind == "argmax" and "argmax" not in base_us and args.dry_cpu):
                base_us["argmax"] = med
            elif name == "xla_flin_topk_k20":
                base_us["topk_k20"] = med
            elif name == "xla_flin_topk_k64":
                base_us["topk_k64"] = med
            ref_u = base_us.get(kind)
            delta_s = f"{med - ref_u:+8.1f}us" if ref_u is not None else "       --"
            print(f"  {name:26s} | {med:8.2f} | {t['p90_us']:8.2f} | {bw:8.1f} | {delta_s:>9s} | {t['launches']:8d}")
        results["timings"][str(N)] = row_res

    # 3. Step-level decode projection (1 x verify R=64 + 3 x MTP R=16)
    if "64" in results["timings"] and "16" in results["timings"]:
        t64 = results["timings"]["64"]
        t16 = results["timings"]["16"]
        base_key = "xla_flin_argmax_nki" if "xla_flin_argmax_nki" in t64 else "xla_flin_argmax_torch"
        base_step = (t64[base_key]["median_us"] + 3.0 * t16[base_key]["median_us"]) / 1e3
        print(f"\n=== Decode Step Projection (1 x R=64 + 3 x R=16, baseline {base_key} = {base_step:.3f} ms/step) ===")
        for name, kind, _, _ in arms:
            if kind != "argmax" or name not in t64 or name not in t16:
                continue
            step_ms = (t64[name]["median_us"] + 3.0 * t16[name]["median_us"]) / 1e3
            print(f"  greedy  {name:24s}: {step_ms:6.3f} ms/step  (delta {step_ms - base_step:+.3f} ms/step)")
        if "nki_topk_wt_k20" in t64 and "nki_argmax_wt_v2048" in t16:
            base_s20 = (t64["xla_flin_topk_k20"]["median_us"] + 3.0 * t16[base_key]["median_us"]) / 1e3
            nki_s20 = (t64["nki_topk_wt_k20"]["median_us"] + 3.0 * t16["nki_argmax_wt_v2048"]["median_us"]) / 1e3
            print(f"  samp20  nki_topk20 + 3x v2048   : {nki_s20:6.3f} ms/step  "
                  f"(vs xla {base_s20:.3f} ms/step, delta {nki_s20 - base_s20:+.3f} ms/step)")
        if "nki_topk_wt_k64" in t64 and "nki_argmax_wt_v2048" in t16:
            base_s64 = (t64["xla_flin_topk_k64"]["median_us"] + 3.0 * t16[base_key]["median_us"]) / 1e3
            nki_s64 = (t64["nki_topk_wt_k64"]["median_us"] + 3.0 * t16["nki_argmax_wt_v2048"]["median_us"]) / 1e3
            print(f"  samp64  nki_topk64 + 3x v2048   : {nki_s64:6.3f} ms/step  "
                  f"(vs xla {base_s64:.3f} ms/step, delta {nki_s64 - base_s64:+.3f} ms/step)")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
