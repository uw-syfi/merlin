"""Standalone 1-core `rt.device_bench` A/B + accuracy self-test for decode QSA `_project_write` fusion.

Measures on real Trainium2 silicon (default: TP4 Hq=6, kv_shards=2, FP8 k/v/comp, NBLK=52000, C=131072, RING=8):
  1. `baseline_full`    current `_decode_project_write` (`FLASHNEXT_QSA_DEC_WRITE_NKI=1`, split raw_gather + cache_write)
  2. `gemm_flin`        XLA `F.linear(x, w["qkv_idx_proj"])` (`[W_out, 2560]`) alone
  3. `gemm_matmul_wt`   XLA `x @ w_t` (pre-transposed `[2560, W_out]`) alone
  4. `gemm_nki`         LNC2 NKI `qsa_dec_qkv_gemm(x, w_t)` alone
  5. `post_swdge`       fused `qsa_dec_post_proj_write` (SWDGE `vector_offset` scatters) alone
  6. `post_hwdge`       fused `qsa_dec_post_proj_write` (dual-queue `scalar_offset` HWDGE scatters) alone
  7. `fused_flin_swdge` drop-in `F.linear` + `post_swdge` (zero weight layout change)
  8. `fused_flin_hwdge` drop-in `F.linear` + `post_hwdge` (zero weight layout change)
  9. `fused_nki_swdge`  `gemm_nki` + `post_swdge` (pre-transposed `w_t`)
 10. `fused_nki_hwdge`  `gemm_nki` + `post_hwdge` (pre-transposed `w_t`)

Usage (1 core on Trainium2):
    NEURON_RT_VISIBLE_CORES=0 NEURON_LOGICAL_NC_CONFIG=2 \
      python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_decode_proj \
      --rows 64,16,48,96 --nblk 52000 --ctx 131072 --tp 4

Dry-run parity check on CPU (`nki.simulate`, small pools):
    PYTHONPATH=/home/ec2-user/merlin.worktrees/agy-dec-proj /home/ec2-user/sim/.venv/bin/python \
      -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_decode_proj \
      --dry-cpu --rows 16,64 --nblk 256 --ctx 16384
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_write as DW
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

EFF_LAYERS_PER_STEP = 13.7  # ~12 QSA layers + MTP draft layers per decode step


def _install_sim_kernels():
    import ml_dtypes
    import nki
    import numpy as np

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_write_nki as DWK

    fp8_np = getattr(ml_dtypes, "float8_e4m3", ml_dtypes.float8_e4m3fn)

    def to_np(t: torch.Tensor):
        t = t.contiguous()
        if t.dtype == torch.bfloat16:
            return t.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        if t.dtype == torch.float8_e4m3fn:
            return t.view(torch.uint8).numpy().view(fp8_np)
        return t.numpy()

    def from_np(a):
        a = np.asarray(a)
        if a.dtype == ml_dtypes.bfloat16:
            return torch.from_numpy(a.view(np.uint16).copy()).view(torch.bfloat16)
        if a.dtype == fp8_np:
            return torch.from_numpy(a.view(np.uint8).copy()).view(torch.float8_e4m3fn)
        return torch.from_numpy(np.ascontiguousarray(a))

    class Sim:
        def __init__(self, fn):
            self.sim = nki.simulate(nki.jit(fn))

        def __getitem__(self, grid):
            def call(*args):
                out = self.sim[grid](*[to_np(a) for a in args])
                return tuple(from_np(o) for o in out) if isinstance(out, (tuple, list)) else from_np(out)
            return call

    DW._KERNELS = {
        "raw_gather": Sim(DWK.qsa_dec_raw_gather),
        "write_kvrc": Sim(DWK.qsa_dec_cache_write_kvrc),
        "write_kvrc_scaled": Sim(DWK.qsa_dec_cache_write_kvrc_scaled),
        "write_kvr": Sim(DWK.qsa_dec_cache_write_kvr),
        "write_kvr_scaled": Sim(DWK.qsa_dec_cache_write_kvr_scaled),
        "post_kvrc_s2": Sim(DWK.qsa_dec_post_proj_write_kvrc_s2),
        "post_kvrc_scaled_s2": Sim(DWK.qsa_dec_post_proj_write_kvrc_scaled_s2),
        "post_kvr_s2": Sim(DWK.qsa_dec_post_proj_write_kvr_s2),
        "post_kvr_scaled_s2": Sim(DWK.qsa_dec_post_proj_write_kvr_scaled_s2),
        "post_kvrc_hwdge_s2": Sim(DWK.qsa_dec_post_proj_write_kvrc_hwdge_s2),
        "post_kvrc_scaled_hwdge_s2": Sim(DWK.qsa_dec_post_proj_write_kvrc_scaled_hwdge_s2),
        "post_kvrc_s4": Sim(DWK.qsa_dec_post_proj_write_kvrc_s4),
        "post_kvrc_scaled_s4": Sim(DWK.qsa_dec_post_proj_write_kvrc_scaled_s4),
        "post_kvr_s4": Sim(DWK.qsa_dec_post_proj_write_kvr_s4),
        "post_kvr_scaled_s4": Sim(DWK.qsa_dec_post_proj_write_kvr_scaled_s4),
        "qkv_gemm": Sim(DWK.qsa_dec_qkv_gemm),
    }


def _make_weights(tp: int, shard: int, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    H = 2560

    def lin(o, i, sc=1.0):
        return (torch.randn(o, i, generator=g) * (sc / i ** 0.5)).to(torch.bfloat16)

    def ln(n):
        return (torch.randn(n, generator=g) * 0.1).to(torch.bfloat16)

    wf = {
        "q_proj": lin(Q.NUM_HEADS * 2 * Q.HEAD_DIM, H),
        "k_proj": lin(Q.NUM_KV_HEADS * Q.HEAD_DIM, H),
        "v_proj": lin(Q.NUM_KV_HEADS * Q.HEAD_DIM, H),
        "o_proj": lin(H, Q.NUM_HEADS * Q.HEAD_DIM),
        "q_norm": ln(Q.HEAD_DIM),
        "k_norm": ln(Q.HEAD_DIM),
        "idx_qk": lin(Q.IDX_PROJ_ROWS, H, sc=2.0),
        "idx_q_ln": ln(Q.IDX_DIM),
        "idx_k_ln": ln(Q.IDX_DIM),
    }
    w = Q.prepare_qsa_weights(Q.shard_qsa_weights(wf, shard, tp))
    w["qkv_idx_proj_t"] = w["qkv_idx_proj"].t().contiguous()
    return w


def _make_decode_inputs(rows: int, lb: int, nblk: int, kv_shards: int, sink_block: int, shard: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    H = 2560
    C = lb * Q.BLOCK_SIZE * kv_shards
    x = (torch.randn(rows, H, generator=g) * 1.0).to(torch.bfloat16)
    lbt = torch.randint(2, nblk, (rows, lb), generator=g, dtype=torch.int32)
    pos = torch.zeros(rows, dtype=torch.int64)
    L = 4 if rows % 4 == 0 else 2
    for b in range(rows // L):
        if b == rows // L - 1 and rows >= 8:
            lbt[b * L:(b + 1) * L] = sink_block
            pos[b * L:(b + 1) * L] = 0
        else:
            row_tbl = torch.randint(2 + (rows // L) * 4, nblk, (lb,), generator=g, dtype=torch.int32)
            blk_base = b * 2 + (shard if b % 3 != 0 else (1 - shard))
            p0 = min(C - L - 4, blk_base * Q.BLOCK_SIZE + (b % 4) * 3)
            for j in range(L):
                pj = p0 + j
                col = min((pj // Q.BLOCK_SIZE) // kv_shards, lb - 1)
                row_tbl[col] = 2 + b * 4 + (pj // Q.BLOCK_SIZE - blk_base)
            for j in range(L):
                lbt[b * L + j] = row_tbl
                pos[b * L + j] = p0 + j
    return x, lbt, pos


def _time_fn(rt, fn, args, iters: int, warm: int, dry: bool) -> dict:
    if dry:
        for _ in range(min(warm, 1)):
            fn(*args)
        t0 = time.perf_counter()
        n = min(iters, 2)
        for _ in range(n):
            fn(*args)
        us = (time.perf_counter() - t0) * 1e6 / n
        return {"median_us": round(us, 2), "min_us": round(us, 2), "p90_us": round(us, 2), "launches": 0, "dry": True}
    res = rt.device_bench(fn, *args, iters=iters, warm=warm)
    launches = list(res["neffs"].values())
    return {
        "median_us": round(res["total_median_ms"] * 1e3, 2),
        "p90_us": round(res["p90_ms"] * 1e3, 2),
        "launches": len(launches),
        "per_launch_us": [round(x["median_ms"] * 1e3, 2) for x in launches],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="64,16,48,96", help="Comma-separated decode row counts R")
    ap.add_argument("--nblk", type=int, default=52000, help="Pool block count")
    ap.add_argument("--ctx", type=int, default=131072, help="Context bucket C")
    ap.add_argument("--ring", type=int, default=8, help="Raw-key ring width")
    ap.add_argument("--tp", type=int, default=4, help="Attention TP (4 -> Hq=6, 2 -> Hq=12)")
    ap.add_argument("--kv-shards", type=int, default=2)
    ap.add_argument("--shard", type=int, default=1)
    ap.add_argument("--dtype", choices=("fp8", "bf16"), default="fp8")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--dry-cpu", action="store_true")
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    os.chdir(tempfile.mkdtemp(prefix="bench_qsa_dec_proj_"))
    row_list = [int(s) for s in args.rows.split(",") if s.strip()]
    kv_dt = Q.FP8 if args.dtype == "fp8" else torch.bfloat16
    SH.configure(args.kv_shards, sink=True)
    lb = args.ctx // (Q.BLOCK_SIZE * args.kv_shards)

    if args.dry_cpu:
        _install_sim_kernels()
        rt = None
        dev = torch.device("cpu")
        cc = lambda f: f
    else:
        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

        dev = rt.device(0)
        cc = rt.compile

    # ---- 1. Mandatory numerical accuracy self-test before any timing
    print(f"=== Accuracy Self-Test (tp={args.tp}, kv_shards={args.kv_shards}, dtype={args.dtype}, ring={args.ring}) ===",
          flush=True)
    acc_results = []
    for r in row_list[:2]:
        for hwdge in (False, True):
            st = DW.post_proj_self_test(
                dev, num_blocks=min(args.nblk, 512), rows=r, lb=min(lb, 256 if args.dry_cpu else lb),
                ring=args.ring, tp=args.tp, kv_shards=args.kv_shards, sink_block=1, shard=args.shard,
                kv_dtype=kv_dt, comp_dtype=kv_dt, write_comp=True, hwdge=hwdge, test_qkv_gemm=(not hwdge),
                compile_fn=cc, log=print,
            )
            acc_results.append(st)

    # ---- 2. Allocate production-sized pools & weights once
    cache = Q.new_cache(args.nblk, 1, device=dev, dtype=kv_dt, ring=args.ring, comp_dtype=kv_dt)
    w_cpu = _make_weights(args.tp, args.shard)
    w = {k: v.to(dev) for k, v in w_cpu.items()}
    rope_tab = Q.make_rope_table(args.ctx + 64).to(dev)
    shard_t = torch.tensor([args.shard], dtype=torch.int64, device=dev)
    q_half, _, _ = Q.qkv_idx_splits(w_cpu)
    Hq = q_half // Q.HEAD_DIM
    w_out = w_cpu["qkv_idx_proj"].shape[0]
    w_mb = w_cpu["qkv_idx_proj"].numel() * 2 / 1e6
    print(f"\n=== Decode QSA _project_write A/B (TP{args.tp}: Hq={Hq}, W_out={w_out}, W={w_mb:.2f} MB, "
          f"NBLK={args.nblk}, C={args.ctx}, {args.dtype}) ===", flush=True)

    all_timings = {}
    for rows in row_list:
        x_c, lbt_c, pos_c = _make_decode_inputs(rows, lb, args.nblk, args.kv_shards, 1, args.shard, seed=100 + rows)
        x_d, lbt_d, pos_d = x_c.to(dev), lbt_c.to(dev), pos_c.to(dev)
        ao_d = F.linear(x_c, w_cpu["qkv_idx_proj"]).to(dev)

        def fn_baseline(x_, lbt_, pos_, sh_, kp_, vp_, rp_, cp_, rt_, wqkv_, wo_, qn_, kn_, iq_, ik_):
            w_ = {"qkv_idx_proj": wqkv_, "q_norm": qn_, "k_norm": kn_, "idx_q_ln": iq_, "idx_k_ln": ik_,
                  "o_proj": wo_}
            c_ = {"k": kp_, "v": vp_, "raw": rp_, "comp": cp_}
            return SH._decode_project_write(x_, w_, c_, rt_, pos_, lbt_, sh_, nki_write="1")

        def fn_gemm_flin(x_, wqkv_):
            return F.linear(x_, wqkv_)

        def fn_gemm_matmul_wt(x_, wt_):
            return torch.matmul(x_, wt_)

        def fn_gemm_nki(x_, wt_):
            return DW.qkv_gemm(x_, wt_)

        def _make_post(hwdge: bool):
            def fn(ao_, lbt_, pos_, sh_, kp_, vp_, rp_, cp_, rt_, qn_, kn_, iq_, ik_):
                w_ = {"q_norm": qn_, "k_norm": kn_, "idx_q_ln": iq_, "idx_k_ln": ik_}
                c_ = {"k": kp_, "v": vp_, "raw": rp_, "comp": cp_}
                q_, qi_, sync_ = DW.post_proj_write(
                    ao_, w_, c_, rt_, pos_, lbt_, sh_,
                    kv_shards=args.kv_shards, sink_block=1, write_comp=True, hwdge=hwdge,
                )
                gate_ = ao_[:, q_half:2 * q_half].view(rows, Hq, Q.HEAD_DIM)
                return q_, gate_, qi_, sync_
            return fn

        def _make_fused(gemm_kind: str, hwdge: bool):
            def fn(x_, lbt_, pos_, sh_, kp_, vp_, rp_, cp_, rt_, wm_, qn_, kn_, iq_, ik_):
                if gemm_kind == "nki":
                    ao_ = DW.qkv_gemm(x_, wm_)
                elif gemm_kind == "matmul_wt":
                    ao_ = torch.matmul(x_, wm_)
                else:
                    ao_ = F.linear(x_, wm_)
                w_ = {"q_norm": qn_, "k_norm": kn_, "idx_q_ln": iq_, "idx_k_ln": ik_}
                c_ = {"k": kp_, "v": vp_, "raw": rp_, "comp": cp_}
                q_, qi_, sync_ = DW.post_proj_write(
                    ao_, w_, c_, rt_, pos_, lbt_, sh_,
                    kv_shards=args.kv_shards, sink_block=1, write_comp=True, hwdge=hwdge,
                )
                gate_ = ao_[:, q_half:2 * q_half].view(rows, Hq, Q.HEAD_DIM)
                return q_, gate_, qi_, sync_
            return fn

        common_tail = (lbt_d, pos_d, shard_t, cache["k"], cache["v"], cache["raw"], cache["comp"],
                       rope_tab)
        norms = (w["q_norm"], w["k_norm"], w["idx_q_ln"], w["idx_k_ln"])

        cases = [
            ("baseline_full", fn_baseline, (x_d, *common_tail, w["qkv_idx_proj"], w["o_proj"], *norms)),
            ("gemm_flin", fn_gemm_flin, (x_d, w["qkv_idx_proj"])),
            ("gemm_matmul_wt", fn_gemm_matmul_wt, (x_d, w["qkv_idx_proj_t"])),
            ("gemm_nki", fn_gemm_nki, (x_d, w["qkv_idx_proj_t"])),
            ("post_swdge", _make_post(False), (ao_d, *common_tail, *norms)),
            ("post_hwdge", _make_post(True), (ao_d, *common_tail, *norms)),
            ("fused_flin_swdge", _make_fused("flin", False), (x_d, *common_tail, w["qkv_idx_proj"], *norms)),
            ("fused_matmul_wt_swdge", _make_fused("matmul_wt", False), (x_d, *common_tail, w["qkv_idx_proj_t"], *norms)),
            ("fused_flin_hwdge", _make_fused("flin", True), (x_d, *common_tail, w["qkv_idx_proj"], *norms)),
            ("fused_nki_swdge", _make_fused("nki", False), (x_d, *common_tail, w["qkv_idx_proj_t"], *norms)),
            ("fused_nki_hwdge", _make_fused("nki", True), (x_d, *common_tail, w["qkv_idx_proj_t"], *norms)),
        ]

        row_res = {}
        print(f"\n--- R={rows} (Hq={Hq}, W_out={w_out}, C={args.ctx}) ---", flush=True)
        print(f"  {'Variant':20s} | {'Median us':>10s} | {'p90 us':>9s} | {'vs base':>9s} | {'13.7L ms':>9s} | launches",
              flush=True)
        print("  " + "-" * 78, flush=True)
        base_us = None
        for name, fn, fn_args in cases:
            if args.dry_cpu and name in ("baseline_full", "fused_flin_hwdge", "fused_nki_hwdge"):
                continue
            r_t = _time_fn(rt, cc(fn), fn_args, args.iters, args.warm, args.dry_cpu)
            row_res[name] = r_t
            us = r_t["median_us"]
            if name == "baseline_full":
                base_us = us
            delta = f"{us - base_us:+8.1f}" if base_us is not None else "       -"
            step_ms = us * EFF_LAYERS_PER_STEP / 1e3
            print(f"  {name:20s} | {us:10.2f} | {r_t['p90_us']:9.2f} | {delta:>9s} | {step_ms:9.2f} | {r_t['launches']}",
                  flush=True)
        all_timings[f"R{rows}"] = row_res

    summary = {
        "config": vars(args),
        "hq": Hq, "w_out": w_out, "w_mb": round(w_mb, 3),
        "accuracy": acc_results,
        "timings": all_timings,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2, default=str))
        print(f"\nWrote summary to {args.out}", flush=True)


if __name__ == "__main__":
    main()
