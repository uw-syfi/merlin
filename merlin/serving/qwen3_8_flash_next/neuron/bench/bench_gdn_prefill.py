"""Track B2 1-core Trainium2 microbenchmark + accuracy self-test for Prefill GDN V2 (`nki_wy_v2` & `nki_wy_fused`).

Compares served `nki_wy` (`gdn_prefill_wy_packed` + XLA `in_proj`/`out_proj` + `wy_window_inputs` glue) against:
  - `nki_wy_v2`    : drop-in aligned-layout WY V2 (zero FP32 broadcast matmuls, 10.5-matmul Schur, ScalarE rsqrt,
                     static `cpw=4` 75% SSM load/store skip, single `conv_pool` gather)
  - `nki_wy_fused` : ONE pure-BF16 LNC2 NKI kernel fusing `in_proj + conv + exact new_conv + WY_v2 + gated RMSNorm
                     + local-heads-first out_proj` (zero `yT`/`yh` HBM round-trips, zero `x.t()`, zero `index_select`).

Usage (1 LNC2 logical core on Trainium2):
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_gdn_prefill --synthetic --iters 30
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_gdn_prefill --model-dir /model --layer 0 --iters 30
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_gdn_prefill --summarize <out_dir>

Neuron SDK 2.33 discipline:
  - NRT `system_profile` only via `runtime.device_bench` (NEVER NTFF, NEVER DGE notifications, NEVER `/dev/shm`).
  - Fresh temp dir for `neuronx-cc` cwd and profile export; watchdog thread for stall protection.
  - Full startup accuracy self-test against fp32 CPU ref across all `WY_WINDOW_CASES` + 3-repeat determinism
    before ANY timing; exits non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common

N_GDN_LAYERS = 36
ROWS_FILE = "gdn_prefill_rows.jsonl"
SUMMARY_FILE = "gdn_prefill_summary.json"

ALL_BENCH = (
    "in_proj_4120", "out_proj",
    "wy_packed_kern", "wy_v2_base_cpw4", "wy_v2_ilv_cpw4", "wy_v2_q64_cpw4", "wy_v2_q64tr_cpw4",
    "wy_v2_no_schur", "wy_v2_no_ssm_dma",
    "wy_post_base_kern", "wy_post_ilv_kern", "wy_post_q64_kern", "wy_post_q64tr_kern",
    "wy_post_ilv_no_outproj",
    "full_nki_wy", "full_nki_wy_v2", "full_nki_wy_fused", "full_nki_wy_post_q64", "full_nki_wy_post_q64tr",
)


def _fmt_err(e: Exception) -> str:
    s = str(e)
    if len(s) > 1400:
        s = s[:400] + " ... " + s[-1000:]
    return f"{type(e).__name__}: {s}"


class _Watchdog:
    def __init__(self, stall_s: float, out_dir: Path):
        self.stall_s, self.out_dir = stall_s, out_dir
        self.label, self.t = "init", time.time()
        threading.Thread(target=self._run, daemon=True).start()

    def step(self, label: str) -> None:
        self.label, self.t = label, time.time()
        print(f"[gdn_pf] {label}", flush=True)

    def _run(self) -> None:
        while True:
            time.sleep(10)
            idle = time.time() - self.t
            if idle > self.stall_s:
                msg = f"STALL: no progress for {idle:.0f}s (limit {self.stall_s:.0f}s) at: {self.label}"
                print(msg, flush=True)
                try:
                    (self.out_dir / "gdn_prefill_stall.txt").write_text(msg + "\n")
                except OSError:
                    pass
                faulthandler.dump_traceback(all_threads=True)
                os._exit(3)


def synthetic_gdn_weights(layer: int = 0, hidden: int = 2560, hk: int = 16, hv: int = 48, d: int = 128) -> dict:
    """Deterministic checkpoint-format BF16/FP32 GDN weights for `--synthetic` runs."""
    import torch

    g = torch.Generator().manual_seed(9000 + layer)
    rn = lambda *s, sc: (torch.randn(*s, generator=g) * sc).bfloat16()  # noqa: E731
    C = (2 * hk + hv) * d
    return {
        "qkv": rn(C, hidden, sc=hidden ** -0.5),
        "z": rn(hv * d, hidden, sc=hidden ** -0.5),
        "b": rn(hv, hidden, sc=hidden ** -0.5),
        "a": rn(hv, hidden, sc=hidden ** -0.5),
        "conv": rn(C, 4, sc=0.3),
        "A_log": torch.log(torch.rand(hv, generator=g) * 15.0 + 1.0),
        "dt_bias": torch.randn(hv, generator=g) * 0.5,
        "norm": (1.0 + 0.1 * torch.randn(d, generator=g)).bfloat16(),
        "out": rn(hidden, hv * d, sc=(hv * d) ** -0.5),
    }


def summarize(out_dir: Path) -> dict:
    p = out_dir / ROWS_FILE
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []
    st_rows = [r for r in rows if r.get("part") == "selftest"]
    timings = {r["name"]: r for r in rows if r.get("part") == "time" and not r.get("error")}
    S = dict(
        selftest_ok=all(r.get("ok") for r in st_rows) if st_rows else None,
        selftest_count=len(st_rows),
        failed_selftests=[dict(name=r.get("name"), error=r.get("error"), worst=r.get("worst"))
                          for r in st_rows if not r.get("ok")],
        errors=[dict(name=r.get("name"), error=r.get("error")) for r in rows if r.get("error")],
        us={k: v["median_us"] for k, v in timings.items()},
        ms_36L={k: round(N_GDN_LAYERS * v["median_us"] / 1e3, 2) for k, v in timings.items()},
        deltas={},
    )
    base = timings.get("full_nki_wy")
    if base:
        b_us = base["median_us"]
        for cand in ("full_nki_wy_v2", "full_nki_wy_post_base", "full_nki_wy_post_ilv",
                     "full_nki_wy_fused", "full_nki_wy_post_q64", "full_nki_wy_post_q64tr"):
            if cand in timings:
                c_us = timings[cand]["median_us"]
                S["deltas"][f"{cand}_vs_base_us"] = round(b_us - c_us, 2)
                S["deltas"][f"{cand}_save_36L_ms"] = round(N_GDN_LAYERS * (b_us - c_us) / 1e3, 2)
                S["deltas"][f"{cand}_speedup"] = round(b_us / max(c_us, 1e-6), 3)
    if "wy_packed_kern" in timings:
        a = timings["wy_packed_kern"]["median_us"]
        for cand in ("wy_v2_base_cpw4", "wy_v2_ilv_cpw4", "wy_v2_q64_cpw4", "wy_v2_q64tr_cpw4"):
            if cand in timings:
                b = timings[cand]["median_us"]
                S["deltas"][f"{cand}_save_us"] = round(a - b, 2)
    if "wy_post_ilv_kern" in timings and "wy_post_ilv_no_outproj" in timings:
        S["deltas"]["post_ilv_outproj_us"] = round(
            timings["wy_post_ilv_kern"]["median_us"] - timings["wy_post_ilv_no_outproj"]["median_us"], 2)
    if "wy_post_ilv_no_outproj" in timings and "wy_v2_ilv_cpw4" in timings:
        S["deltas"]["post_vs_v2_gap_us"] = round(
            timings["wy_post_ilv_no_outproj"]["median_us"] - timings["wy_v2_ilv_cpw4"]["median_us"], 2)
    return S


def print_summary(S: dict) -> None:
    print(f"== Track B2 Prefill GDN V2 bench: selftest_ok={S['selftest_ok']} ({S['selftest_count']} checks)",
          flush=True)
    for k in ALL_BENCH:
        if k in S["us"]:
            print(f"   {k:20s}: {S['us'][k]:8.2f} us  (36L = {S['ms_36L'][k]:6.2f} ms)", flush=True)
    if S["deltas"]:
        print("   DELTAS: " + ", ".join(f"{k}={v}" for k, v in S["deltas"].items()), flush=True)
    for e in S["failed_selftests"] + S["errors"]:
        print(f"   ERROR {e}", flush=True)
    print("GDN_PREFILL_SUMMARY " + json.dumps(S, default=str)[:2000], flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--Tw", type=int, default=512)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--model-dir", default=os.environ.get("QWEN_MODEL_DIR", "/model"))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--ssm-dtype", default="fp32", choices=("fp32", "bf16"))
    ap.add_argument("--conv-dtype", default="bf16", choices=("bf16", "fp32"))
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--stall", type=float, default=900.0)
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="")
    ap.add_argument("--summarize", default=None)
    a = ap.parse_args()

    if a.summarize:
        print_summary(summarize(Path(a.summarize)))
        return 0

    out_dir = common.out_dir()
    rows_path = out_dir / ROWS_FILE
    if rows_path.exists():
        rows_path.unlink()

    def write_row(**kw):
        row = dict(time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), T=a.T, Tw=a.Tw, tp=a.tp,
                   layer=a.layer, ssm_dtype=a.ssm_dtype, conv_dtype=a.conv_dtype, **kw)
        with open(rows_path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        print("ROW " + json.dumps(row, default=str)[:1600], flush=True)

    # Pin to first visible core if multiple were granted
    cores = common.job_cores(1)
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[0])
    os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{common.free_port()}"
    os.environ.setdefault("NEURON_RT_DISABLE_EXECUTION_BARRIER", "1")

    wd = _Watchdog(a.stall, out_dir)
    work_tmp = Path(common.fresh_tmp("gdn_pf_cwd_"))
    old_cwd = os.getcwd()
    os.chdir(work_tmp)

    import torch
    import torch.nn.functional as F
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G

    try:
        dev = rt.device(0)
        dims = G.gdn_dims(tp=a.tp)
        ssm_dt = torch.bfloat16 if a.ssm_dtype == "bf16" else torch.float32
        conv_dt = torch.float32 if a.conv_dtype == "fp32" else torch.bfloat16
        wd.step(f"load weights (layer={a.layer}, synthetic={a.synthetic}, tp={a.tp})")
        w_full = synthetic_gdn_weights(a.layer) if a.synthetic else G.load_gdn_weights(a.model_dir, a.layer)
        w = G.prepare_gdn_weights(G.shard_gdn_weights(w_full, 0, a.tp), dev,
                                  impls=("torch", "nki_wy", "nki_wy_v2", "nki_wy_fused"))

        skip = {s.strip() for s in a.skip.split(",") if s.strip()}
        want = {s.strip() for s in a.only.split(",") if s.strip()} or set(ALL_BENCH)
        failures = []

        # ---- 1. Accuracy self-tests (fp32 ref + mutual diff on valid rows + 3-repeat determinism)
        if "selftest" not in skip:
            st_impls = ("nki_wy", "nki_wy_v2", "nki_wy_fused", "nki_wy_post_q64", "nki_wy_post_q64tr")
            for impl in st_impls:
                wd.step(f"selftest: {impl}")
                try:
                    res = G.prefill_wy_window_self_test(w, dims, dev, T=a.T, Tw=a.Tw, nki_control=False,
                                                        conv_dtype=conv_dt, ssm_dtype=ssm_dt, impl=impl)
                    write_row(part="selftest", name=f"selftest_{impl}", ok=res["ok"], worst=res["worst"])
                except Exception as e:  # noqa: BLE001
                    err = _fmt_err(e)
                    write_row(part="selftest", name=f"selftest_{impl}", ok=False, error=err)
                    failures.append(f"{impl}: {err}")

            # 3-repeat determinism (all rows) + mutual parity vs nki_wy (valid rows only!) on case 0
            wd.step("selftest: determinism + mutual parity")
            try:
                W = a.T // a.Tw
                nv0, rq, fresh = G.WY_WINDOW_CASES[0] if W == 4 else ((a.T - 58,), (0,), ())
                sc = (lambda n: n * a.Tw // 512 if n != 1 else 1) if W == 4 else (lambda n: n)  # noqa: E731
                nv_list = [sc(n) for n in nv0]
                valid = torch.cat([torch.arange(wi * a.Tw, wi * a.Tw + n) for wi, n in enumerate(nv_list) if n > 0])
                nv = torch.tensor(nv_list, dtype=torch.int64, device=dev)
                nreq = max(rq) + 1
                S_pool = 2 + 2 * nreq
                g_rng = torch.Generator().manual_seed(777)
                cp0, sp0 = G.new_state_pools(S_pool, dims, "cpu", conv_dt, ssm_dtype=ssm_dt)
                cp0.copy_(torch.randn(cp0.shape, generator=g_rng).to(conv_dt))
                sp0.copy_((torch.randn(sp0.shape, generator=g_rng) * 0.05).to(ssm_dt))
                slots = torch.tensor([0 if r < 0 else 2 + 2 * r for r in rq], dtype=torch.int64, device=dev)
                x_d = torch.randn(a.T, dims.hidden, generator=g_rng).bfloat16().to(dev)
                ys = {}
                for impl in st_impls:
                    cfn = rt.compile(lambda xi, ci, si, nvi, sli, im=impl:
                                     G.gdn_prefill_windows(xi, w, ci, si, nvi, sli, dims, a.Tw, impl=im).contiguous())
                    reps = []
                    for _ in range(3):
                        c_d, s_d = cp0.clone().to(dev), sp0.clone().to(dev)
                        y_r = cfn(x_d, c_d, s_d, nv, slots).cpu().float()
                        reps.append(y_r)
                    rep_diff = float(max((reps[0] - reps[1]).abs().max(), (reps[0] - reps[2]).abs().max()))
                    ys[impl] = (reps[0], rep_diff)
                rel = lambda u, v: float((u - v).norm() / v.norm().clamp_min(1e-30))  # noqa: E731
                diffs = {f"{im}_vs_base": rel(ys[im][0][valid], ys["nki_wy"][0][valid]) for im in st_impls[1:]}
                max_rep = max(v[1] for v in ys.values())
                ok = max_rep == 0.0 and all(v < 1.5e-2 for v in diffs.values())
                write_row(part="selftest", name="selftest_mutual_b05", ok=ok, max_rep_diff=max_rep, **diffs)
                if not ok:
                    failures.append(f"mutual_b05: diffs={diffs} rep={max_rep}")
            except Exception as e:  # noqa: BLE001
                err = _fmt_err(e)
                write_row(part="selftest", name="selftest_mutual_b05", ok=False, error=err)
                failures.append(f"mutual_b05: {err}")

        # ---- 2. Timing inputs & helpers
        W = a.T // a.Tw
        cpw = a.Tw // 128
        g_rng = torch.Generator().manual_seed(2026)
        S_pool = 16
        cp_d, sp_d = G.new_state_pools(S_pool, dims, dev, conv_dt, ssm_dtype=ssm_dt)
        cp_d.copy_(torch.randn(cp_d.shape, generator=g_rng).to(conv_dt).to(dev))
        sp_d.copy_((torch.randn(sp_d.shape, generator=g_rng) * 0.05).to(ssm_dt).to(dev))
        x_d = torch.randn(a.T, dims.hidden, generator=g_rng).bfloat16().to(dev)
        nv_d = torch.full((W,), a.Tw, dtype=torch.int64, device=dev)
        slots_d = torch.arange(2, 2 + 2 * W, 2, dtype=torch.int64, device=dev)
        yh_d = torch.randn(a.T, dims.hv * dims.dv, generator=g_rng).bfloat16().to(dev)
        pad_rows = (-w["qkvzba"].shape[0]) % 128
        w_qkv_pad = F.pad(w["qkvzba"].cpu(), (0, 0, 0, pad_rows)).contiguous().to(dev)

        def time_one(name: str, fn, *args):
            if name not in want:
                return
            wd.step(f"time: {name}")
            prof_d = Path(common.fresh_tmp(f"gdn_prof_{name}_"))
            try:
                c = rt.compile(fn)
                t0 = time.time()
                rt.wait(c(*args))
                comp_s = round(time.time() - t0, 1)
                res = rt.device_bench(c, *args, iters=a.iters, warm=a.warm, prof_dir=str(prof_d))
                med_us = round(1e3 * res["total_median_ms"], 2)
                p90_us = round(1e3 * res["p90_ms"], 2)
                write_row(part="time", name=name, median_us=med_us, p90_us=p90_us,
                          compile_s=comp_s, launches=len(res["neffs"]), neffs=res["neffs"])
            except Exception as e:  # noqa: BLE001
                err = _fmt_err(e)
                write_row(part="time", name=name, error=err)
            finally:
                shutil.rmtree(prof_d, ignore_errors=True)

        # (a) XLA GEMM controls
        time_one("in_proj_4120", lambda xi, wi: torch.matmul(wi, xi.t()).contiguous(), x_d, w["qkvzba"])
        time_one("out_proj", lambda yi, wo: F.linear(yi, wo).contiguous(), yh_d, w["out"])

        # (b) Standalone WY kernels (pre-built inputs on device)
        w_cpu = {k: v.cpu() for k, v in w.items()}
        wy_args_c1, _ = G.wy_window_inputs(x_d.cpu(), w_cpu, cp_d.cpu(), sp_d.cpu(),
                                           nv_d.cpu(), slots_d.cpu(), dims, a.Tw, ssm_at_window_end=False)
        wy_args_c4, _ = G.wy_window_inputs(x_d.cpu(), w_cpu, cp_d.cpu(), sp_d.cpu(),
                                           nv_d.cpu(), slots_d.cpu(), dims, a.Tw, ssm_at_window_end=True)
        wy_c1_d = tuple(t.contiguous().to(dev) for t in wy_args_c1)
        wy_c4_d = tuple(t.contiguous().to(dev) for t in wy_args_c4)

        time_one("wy_packed_kern", lambda *aa: G._wy_kernel()[G.WY_GRID](*aa), *wy_c1_d)
        if cpw == 4:
            time_one("wy_v2_base_cpw4", lambda *aa: G._wy_v2_kernel("wy_v2_base_cpw4")[G.WY_GRID](*aa), *wy_c4_d)
            time_one("wy_v2_ilv_cpw4", lambda *aa: G._wy_v2_kernel("wy_v2_ilv_cpw4")[G.WY_GRID](*aa), *wy_c4_d)
            time_one("wy_v2_q64_cpw4", lambda *aa: G._wy_v2_kernel("wy_v2_q64_cpw4")[G.WY_GRID](*aa), *wy_c4_d)
            time_one("wy_v2_q64tr_cpw4", lambda *aa: G._wy_v2_kernel("wy_v2_q64tr_cpw4")[G.WY_GRID](*aa), *wy_c4_d)
            time_one("wy_v2_no_schur", lambda *aa: G._wy_v2_kernel("wy_v2_cpw4_no_schur")[G.WY_GRID](*aa), *wy_c4_d)
            time_one("wy_v2_no_ssm_dma", lambda *aa: G._wy_v2_kernel("wy_v2_cpw4_no_ssm_dma")[G.WY_GRID](*aa), *wy_c4_d)

            post_args, _ = G.wy_post_window_inputs(x_d.cpu(), w_cpu, cp_d.cpu(), sp_d.cpu(),
                                                   nv_d.cpu(), slots_d.cpu(), dims, a.Tw)
            post_d = tuple(t.contiguous().to(dev) for t in post_args)
            time_one("wy_post_base_kern", lambda *aa: G._wy_post_kernel("wy_post_base_cpw4")[G.WY_GRID](*aa)[0], *post_d)
            time_one("wy_post_ilv_kern", lambda *aa: G._wy_post_kernel("wy_post_ilv_cpw4")[G.WY_GRID](*aa)[0], *post_d)
            time_one("wy_post_q64_kern", lambda *aa: G._wy_post_kernel("wy_post_q64_cpw4")[G.WY_GRID](*aa)[0], *post_d)
            time_one("wy_post_q64tr_kern", lambda *aa: G._wy_post_kernel("wy_post_q64tr_cpw4")[G.WY_GRID](*aa)[0], *post_d)
            time_one("wy_post_ilv_no_outproj",
                     lambda *aa: G._wy_post_kernel("wy_post_ilv_no_outproj")[G.WY_GRID](*aa)[0], *post_d)

        # (c) Full end-to-end window regions (XLA in_proj + metadata + NKI kernel + conv_pool scatter)
        for name, impl in (("full_nki_wy", "nki_wy"), ("full_nki_wy_v2", "nki_wy_v2"),
                           ("full_nki_wy_fused", "nki_wy_fused"),
                           ("full_nki_wy_post_q64", "nki_wy_post_q64"),
                           ("full_nki_wy_post_q64tr", "nki_wy_post_q64tr")):
            time_one(name, lambda xi, ci, si, nvi, sli, im=impl:
                     G.gdn_prefill_windows(xi, w, ci, si, nvi, sli, dims, a.Tw, impl=im).contiguous(),
                     x_d, cp_d, sp_d, nv_d, slots_d)

        S = summarize(out_dir)
        (out_dir / SUMMARY_FILE).write_text(json.dumps(S, indent=1, default=str))
        print_summary(S)
        rc = 1 if failures else 0
        print(f"GDN_PREFILL_EXIT {rc}", flush=True)
        return rc
    finally:
        os.chdir(old_cwd)
        shutil.rmtree(work_tmp, ignore_errors=True)


if __name__ == "__main__":
    common.main_guard(main)
