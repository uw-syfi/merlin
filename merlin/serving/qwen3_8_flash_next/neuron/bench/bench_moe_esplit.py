"""Device bench of plan 54 J1 on the served prefill path (sys/qwen-pd16-combine, PD_PREFILL_IMPLS moe_routed
fp8_ws_dq, moe_shared torch_own): the expert-split x8pc prefill MoE kernel with the combine inside it (`moe_esplit`)
at T = 8192 on the EP16 rank (E_L = 32), against the served routed pieces (ws_dq's mapping, kernel and combine). Solo
arms on one LNC2 core; a contention arm runs es_dr on the chip's 4 logical cores at once.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_esplit --out $VIBESYS_ARTIFACTS_DIR

0. Startup checks before any timing (a failing impl is left out of the timing; exit 1 at the end on any failure; a
   fatal runtime error (the core is unusable after it, as j207's es_dr hang left it) saves what there is and exits
   1 at once): es_dr / es_dr_sa / es_p16 by `moe_esplit.es_self_test` (the host emulation of their numerics rel
   < 5e-3, the fp32 reference rel < 0.1, rows without a local expert exactly 0) at T = 8192 uniform / skew / text
   (the real router on the text rows) / hot (one expert in every row) / all (10 local experts per token) and T =
   512 padded / none / sparse3; the served control fp8_ws_dq by `moe.fp8_routed_self_test` at T = 8192.
(a) Kernel alone, the tables as inputs (built on the host outside the timed region; the builder's time is
   reported), at the 4 sets layers --layers x routings random / text: es_dr, es_dr_sa, es_p16 and the ablations
   es_dma (every DMA, no compute), es_dma_w (header + weight stream), es_pe (no DMA in the loop), es_when (es_dr
   plus the j207 version's 12 register loops per trip: the block boundaries' cost). Per set and program: the table
   stats (positions, units, null units and blocks, S / M blocks, zero tiles, phase-2 tiles and gathers, stage
   blocks) and the bytes the kernel moves (derived from the stats); GB/s per program = those bytes / the device time
   (derived).
(b) The served routed pieces at the same sets, on operands made on the device by earlier regions: ws_k_raw (the
   ws_dq kernel alone), ws_k_comb (kernel + combine -> BF16: program.py's "experts" + "combine" stages) and ws_full
   (wstat_inputs + kernel + combine -> BF16 from x and the routing: + its "map" stage; what esplit with plan 55's
   device table prep replaces).
(c) Contention: es_dr at layer --layers[0] random on the chip's 4 logical cores at once (this process on its
   core, 3 child processes on the others, a shared go file, --contention-s of back-to-back calls each, each child
   checked bitwise against this process's output first): per core the median over the middle 80% of its calls.
Lines (plan 54, es_dr, kernel alone): go <= 700 us at L1 random and <= 800 at L1 text; stretch <= 500; kill > 900
at L1 random. Device time from the NRT system profile only (no NTFF, no DGE notifications). Safeguards: cwd in a
fresh temp dir, a watchdog, the core pinned, a local NEURON_RT_ROOT_COMM_ID. Output: moe_esplit.json (rewritten
after every region).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch

from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import (Watchdog, detect_sysfs_core,
                                                                         device_weights, load_moe, text_proxy_rows)

SRC = Path(__file__).resolve().parents[1]
KERNEL_FILES = ("ops/moe_esplit_nki.py", "ops/moe_esplit.py", "ops/fp8_dynamic.py", "ops/moe_fp8x8_nki.py",
                "ops/moe_wstat_nki.py", "ops/moe_wstat.py", "ops/moe.py")
WS = "fp8_ws_dq"
ES_CORRECT = ("es_dr", "es_dr_sa", "es_p16")
ES_ABL = ("es_dma", "es_dma_w", "es_pe", "es_when")
SYN_CASES = ((8192, "uniform"), (8192, "skew"), (8192, "hot"), (8192, "all"), (512, "padded"), (512, "none"),
             (512, "sparse3"))
GO_RANDOM_US, GO_TEXT_US, STRETCH_US, KILL_US = 700.0, 800.0, 500.0, 900.0
MODULE = "merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_esplit"
FATAL = re.compile(r"nrta status|status=\d+|NRT_|FATAL|Failed to schedule|execution timeout")


def device_sweep(rt, fn, arg_sets, iters: int, warm: int = 3) -> list:
    """Device time per argument set of one compiled region, all sets in ONE NRT system profile: per set the median /
    min / p90 over iters calls of the summed device time of the call's launches (plans 24 / 31 / 33)."""
    for args in arg_sets:  # synced per set: NRT queues at most 63 unsynced executions per core
        out = None
        for _ in range(warm):
            out = fn(*args)
        rt.wait(out)
    root = Path(tempfile.mkdtemp(prefix="nprof_", dir=os.environ.get("TMPDIR", "/tmp")))
    runtime = torch.classes.neuron.Runtime()
    runtime.start_profiling(str(root), ["system_profile"], [0], None, None)
    try:
        for args in arg_sets:
            for _ in range(iters):
                rt.wait(fn(*args))
    finally:
        runtime.stop_profiling()
    try:
        sessions = sorted(p for p in root.glob("*/*") if p.is_dir())
        if len(sessions) != 1:
            raise RuntimeError(f"expected one profile session under {root}, found {len(sessions)}")
        export = root / "trace.json"
        subprocess.run([rt.EXPLORER, "view", "-d", str(sessions[0]), "--output-format", "json",
                        "--ignore-device-profile", "--system-trace-filter-event-type", "nc_exec_running",
                        "--output-file", str(export), "--disable-ui", "--force"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=900)
        ex = rt.device_executions(export)
        n = len(arg_sets) * iters
        if not ex or len(ex) % n:
            raise RuntimeError(f"{len(ex)} executions in the profile is not a multiple of {n}")
        k = len(ex) // n
        res = []
        for s in range(len(arg_sets)):
            calls = sorted(sum(ms for _, ms, _ in ex[(s * iters + c) * k:(s * iters + c + 1) * k])
                           for c in range(iters))
            res.append(dict(device_us=round(1e3 * statistics.median(calls), 2), min_us=round(1e3 * calls[0], 2),
                            p90_us=round(1e3 * calls[int(0.9 * (iters - 1))], 2), launches=k))
        return res
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _profile_calls(rt, f, args, secs: float) -> dict:
    """Back-to-back synced calls of f for secs under the NRT system profile -> per-call device time over the middle
    80% of the calls (the window the 4 processes of the contention arm share)."""
    root = Path(tempfile.mkdtemp(prefix="nprof_", dir=os.environ.get("TMPDIR", "/tmp")))
    runtime = torch.classes.neuron.Runtime()
    runtime.start_profiling(str(root), ["system_profile"], [0], None, None)
    n, t0 = 0, time.time()
    try:
        while time.time() - t0 < secs:
            rt.wait(f(*args))
            n += 1
    finally:
        runtime.stop_profiling()
    t1 = time.time()
    try:
        sessions = sorted(p for p in root.glob("*/*") if p.is_dir())
        if len(sessions) != 1:
            raise RuntimeError(f"expected one profile session under {root}, found {len(sessions)}")
        export = root / "trace.json"
        subprocess.run([rt.EXPLORER, "view", "-d", str(sessions[0]), "--output-format", "json",
                        "--ignore-device-profile", "--system-trace-filter-event-type", "nc_exec_running",
                        "--output-file", str(export), "--disable-ui", "--force"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=900)
        ex = rt.device_executions(export)
        if not ex or len(ex) % n:
            raise RuntimeError(f"{len(ex)} executions in the profile is not a multiple of {n} calls")
        k = len(ex) // n
        calls = [sum(ms for _, ms, _ in ex[c * k:(c + 1) * k]) for c in range(n)]
        mid = sorted(calls[n // 10:n - n // 10])
        return dict(calls=n, launches=k, wall_start=t0, wall_end=t1, device_us=round(1e3 * statistics.median(mid), 2),
                    min_us=round(1e3 * mid[0], 2), p90_us=round(1e3 * mid[int(0.9 * (len(mid) - 1))], 2))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _pin(core: int):
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(core)
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{sk.getsockname()[1]}"


def _es_inputs(E, host, pc_dev, x, T, variant, dev):
    """(device args of an esplit kernel call, table stats) for x [T, H] routed by the layer's router (host)."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M

    EL, es = host["w_gu"].shape[0], int(host["expert_start"])
    tw, tid, _ = M.moe_router_torch_topk_first(x.float(), host["gate"].float())
    tabs, st = E.esplit_tables(E.local_affinities(tw.float(), tid, es, EL))
    return (x.to(dev), *E.pc_forms(pc_dev), *E.table_args(variant, tabs, dev)), st


def child_main(a):
    """Contention child: es_dr on one core; bitwise check against the parent's output; ready, go, timed calls."""
    sync = Path(a.sync_dir)
    os.chdir(tempfile.mkdtemp(prefix="moe_esplit_child_"))
    _pin(a.child_core)
    res = {"core": a.child_core, "ok": False}
    out_path = sync / f"child_{a.child_core}.json"
    try:
        wd = Watchdog(a.stall_s, sync)
        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
        from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit as E

        dev = rt.device(0)
        res["sysfs_core"] = detect_sysfs_core(dev)[0]
        L_ = int(a.layers.split(",")[0])
        wd.step(f"child {a.child_core}: load layer {L_}")
        host = load_moe(a.model_dir, L_, a.rank, world=16, ep=16)
        pc_dev, _ = E.pc_device(host, dev)
        H = host["w_gu"].shape[1]
        x = torch.randn(a.np_T, H, generator=torch.Generator().manual_seed(a.np_T)).to(torch.bfloat16)
        args, _ = _es_inputs(E, host, pc_dev, x, a.np_T, "es_dr", dev)
        kern = E._KERNELS["es_dr"][E.NPROG]
        f = rt.compile(lambda *o: kern(*o)[0])
        wd.step(f"child {a.child_core}: compile + check")
        y = f(*args).cpu()
        ref = torch.load(sync / "ref.pt")
        res["bitwise_equal_to_parent"] = bool(torch.equal(y, ref))
        if not res["bitwise_equal_to_parent"]:
            res["rel_to_parent"] = float((y.float() - ref.float()).norm() / ref.float().norm())
            raise RuntimeError(f"core {a.child_core}: es_dr output differs from the parent's: {res}")
        for _ in range(3):
            y = f(*args)
        rt.wait(y)
        (sync / f"ready_{a.child_core}").write_text("1")
        wd.step(f"child {a.child_core}: wait for go")
        t0 = time.time()
        while not (sync / "go").exists():
            if time.time() - t0 > a.go_timeout_s:
                raise RuntimeError("no go file")
            time.sleep(0.005)
        wd.step(f"child {a.child_core}: timed calls")
        res.update(_profile_calls(rt, f, args, a.contention_s))
        res["ok"] = True
    except Exception as e:  # noqa: BLE001 - the parent reads the error
        res["error"] = f"{type(e).__name__}: {str(e)[-2000:]}"
        traceback.print_exc()
        (sync / f"ready_{a.child_core}").write_text("0")
    out_path.write_text(json.dumps(res, indent=1))
    print("CHILD " + json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "."))
    ap.add_argument("--model-dir", default=os.environ.get("QWEN_MODEL_DIR", "/model"))
    ap.add_argument("--layers", default="1,40")
    ap.add_argument("--dec-layer", type=int, default=1, help="the self-tests' layer")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--np-T", type=int, default=8192)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--skip", default="", help="comma list: selftest,kernels,controls,contention")
    ap.add_argument("--stall-s", type=float, default=1500.0)
    ap.add_argument("--contention-s", type=float, default=4.0)
    ap.add_argument("--go-timeout-s", type=float, default=1200.0)
    ap.add_argument("--contention-child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--child-core", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--sync-dir", default="", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.contention_child:
        child_main(a)
        return
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(tempfile.mkdtemp(prefix="moe_esplit_bench_"))  # neuronx-cc writes into its cwd: never the repo
    from merlin.serving.qwen3_8_flash_next.service.profiles import parse_cores

    vis_env = os.environ.get("NEURON_RT_VISIBLE_CORES")
    cores = parse_cores(vis_env or "0")
    core = cores[0]
    chip = [c for c in cores if c // 4 == core // 4][:4]  # the logical cores of core's chip that the job holds
    _pin(core)
    wd = Watchdog(a.stall_s, out)
    skip = {s for s in a.skip.split(",") if s}

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit as E
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_wstat as W  # registers fp8_ws_dq

    res = {"env": rt.env_summary(), "visible_cores_env": vis_env, "core": core, "chip_cores": chip, "rank": a.rank,
           "args": vars(a), "sha256": {f: hashlib.sha256((SRC / f).read_bytes()).hexdigest() for f in KERNEL_FILES},
           "esplit_src_tag": getattr(getattr(E, "K", None), "SRC_TAG", None),
           "self_test": {}, "kernels": [], "tables": [], "controls": [], "contention": {}, "errors": []}
    path = out / "moe_esplit.json"

    def save():
        path.write_text(json.dumps(res, indent=1))

    def fatal_exit(where: str, e: BaseException):
        """A fatal runtime error leaves the core unusable (j207: every later execution failed to schedule): save what
        there is and exit 1 now."""
        res["fatal"] = f"{where}: {type(e).__name__}: {str(e)[-3000:]}"
        save()
        print(f"FATAL RUNTIME ERROR at {where}; exiting: {res['fatal'][:2000]}", flush=True)
        sys.stdout.flush()
        os._exit(1)

    save()
    dev = rt.device(0)
    res["sysfs_core"] = detect_sysfs_core(dev)[0]
    cache = {}

    def weights(L_: int):
        """(host FP8 weights, device FP8 weights (ws_dq), device x8pc forms, host x8pc forms)."""
        if L_ not in cache:
            wd.step(f"load EP16 layer {L_}")
            host = load_moe(a.model_dir, L_, a.rank, world=16, ep=16)
            pc_dev, pc_host = E.pc_device(host, dev)
            cache[L_] = (host, device_weights(M, host, dev), pc_dev, pc_host)
        return cache[L_]

    LD = a.dec_layer
    host0 = weights(LD)[0]
    H, EL = host0["w_gu"].shape[1], host0["w_gu"].shape[0]
    T = a.np_T
    # HBM per call at T (derived): out BF16 [T + 256, H], the stage fp32 per bucket (the self-tests' "all" case takes
    # the largest), the tables; the weights per layer: FP8 + x8pc forms
    sz = E.table_rows(T, EL)
    tab_b = (sz["Up"] * E.NPROG * E.HD + E.NPROG * sz["Up"] * 128 * (E.IDXC + E.NB) + E.NPROG * sz["NZR"] * 128
             + E.NPROG * sz["NMT"] * 128 * (E.k_max(EL) + 1)) * 4
    res["hbm_per_call_mb"] = {f"nmb_{b}": round(((T + 256) * H * 2 + ((2 + b) * 128 + 1) * H * 4 + tab_b) / 1e6, 1)
                              for b in E.stage_buckets(T, EL)}
    res["hbm_weights_per_layer_mb"] = round(2 * EL * 3 * H * M.INTER / 1e6, 1)
    save()

    text = {}

    def xs_for(T_, routings):
        if "text" in routings and "rows" not in text:
            text["rows"] = text_proxy_rows(a.model_dir, max(T_, T))
        return {r: (torch.randn(T_, H, generator=torch.Generator().manual_seed(T_)).to(torch.bfloat16)
                    if r == "random" else text["rows"][:T_].contiguous()) for r in routings}

    # ---- 0. startup checks
    failed = {}

    def check(name: str, fn):
        wd.step(f"self-test {name}")
        try:
            res["self_test"][name] = {"passed": True, "cases": fn()}
        except Exception as e:  # noqa: BLE001 - record, print both values, drop what it covers
            failed[name] = f"{type(e).__name__}: {str(e)[-3000:]}"
            res["self_test"][name] = {"passed": False, "error": failed[name]}
            traceback.print_exc()
            print(f"SELF-TEST FAILED {name}: {failed[name]}", flush=True)
            if FATAL.search(str(e)):
                fatal_exit(f"self-test {name}", e)
        print("SELFTEST " + json.dumps({name: res["self_test"][name].get("passed")}), flush=True)
        save()

    if "selftest" not in skip:
        host, _, _, pc = weights(LD)
        xt = xs_for(T, ["text"])["text"]
        tw_t, tid_t, _ = M.moe_router_torch_topk_first(xt.float(), host["gate"].float())
        cases = [*SYN_CASES[:2], (T, "text", xt, tw_t, tid_t), *SYN_CASES[2:]]
        for v in ES_CORRECT:
            check(v, lambda v=v: E.es_self_test(host, pc, dev, v, cases))
        if "controls" not in skip:
            check(WS, lambda: M.fp8_routed_self_test(host, dev, rows=(T,), routed=WS))

    def ok(name: str) -> bool:
        if name in ES_ABL:  # es_dr's tables and engine work
            return "es_dr" not in failed
        return name not in failed

    def run_region(stage: str, name: str, fn, arg_sets, labels: list[dict], iters: int) -> list:
        rows = []
        try:
            wd.step(f"{stage} {name}: compile + load")
            t0 = time.time()
            f = rt.compile(fn)
            for args in arg_sets:  # one NEFF per stage bucket
                rt.wait(f(*args))
            first_s = round(time.time() - t0, 1)
            wd.step(f"{stage} {name}: sweep")
            meas = device_sweep(rt, f, arg_sets, iters)
            for lab, m in zip(labels, meas):
                row = dict(stage=stage, region=name, compile_first_call_s=first_s, **lab, **m)
                rows.append(row)
                print("ROW " + json.dumps(row), flush=True)
        except Exception as e:  # noqa: BLE001 - keep the other regions
            res["errors"].append(f"{stage} {name}: {type(e).__name__}: {str(e)[-1500:]}")
            traceback.print_exc()
            if FATAL.search(str(e)):
                fatal_exit(f"{stage} {name}", e)
        return rows

    layers = [int(v) for v in a.layers.split(",") if v]
    RT = ["random", "text"]
    xs = xs_for(T, RT)
    xd = {r: v.to(dev) for r, v in xs.items()}
    routes = {}
    for L_ in layers:
        host = weights(L_)[0]
        for r in RT:
            tw, tid, _ = M.moe_router_torch_topk_first(xs[r].float(), host["gate"].float())
            routes[(L_, r)] = (tw.float(), tid)
    sets = [(L_, r) for L_ in layers for r in RT]

    # ---- (a) kernels alone, tables as inputs
    es_args = {}
    if "kernels" not in skip:
        for variant in (*ES_CORRECT, *ES_ABL):
            if not ok(variant):
                continue
            arg_sets, labels = [], []
            for L_, r in sets:
                host, _, pc_dev, _ = weights(L_)
                tw, tid = routes[(L_, r)]
                es = int(host["expert_start"])
                t_0 = time.perf_counter()
                tabs, st = E.esplit_tables(E.local_affinities(tw, tid, es, EL))
                build_ms = round(1e3 * (time.perf_counter() - t_0), 2)
                args = (xd[r], *E.pc_forms(pc_dev), *E.table_args(variant, tabs, dev))
                arg_sets.append(args)
                labels.append(dict(variant=variant, T=T, layer=L_, routing=r, stage_nmb=st["stage_nmb"]))
                if variant == "es_dr":
                    res["tables"].append(dict(variant=variant, layer=L_, routing=r, build_ms=build_ms,
                                              bytes_per_program=E.stats_bytes(st, H, M.INTER),
                                              **{k: v for k, v in st.items() if k != "build_ms"}))
                if variant == "es_dr":
                    es_args[(L_, r)] = args
            kern = E._KERNELS[variant][E.NPROG]
            res["kernels"].extend(run_region("kernel", variant, lambda *o, kern=kern: kern(*o)[0], arg_sets, labels,
                                             a.iters))
            save()

    # ---- (b) the served routed pieces (program.py moe_prefill at op granularity: map, experts, combine)
    if "controls" not in skip and ok(WS):
        try:
            ws_k = W.wstat_kernel("ws_dq")[W.NPROG]
            P = W.ROWS["ws_dq"]
            raw_sets, full_sets, labels = [], [], []
            for L_, r in sets:
                host, w, _, _ = weights(L_)
                es = int(host["expert_start"])
                tw, tid = routes[(L_, r)]
                wd.step(f"control operands L{L_} {r}")
                twd, tidd = tw.to(dev), tid.long().to(dev)
                wso = tuple(rt.compile(lambda x_, tw_, tid_, w_, es=es: W.wstat_inputs(x_, tw_, tid_, w_, es, P))(
                    xd[r], twd, tidd, w))
                rt.wait(wso[0])
                raw_sets.append(wso)
                full_sets.append((xd[r], twd, tidd, w))
                labels.append(dict(T=T, layer=L_, routing=r))
            res["controls"].extend(run_region("control", "ws_k_raw", lambda *o: ws_k(*o), raw_sets,
                                              [dict(lab, impl="ws_k_raw") for lab in labels], a.iters))
            save()
            res["controls"].extend(run_region(
                "control", "ws_k_comb", lambda *o: W.combine(ws_k(*o), T, H).to(torch.bfloat16), raw_sets,
                [dict(lab, impl="ws_k_comb") for lab in labels], a.iters))
            save()
            es0 = int(weights(layers[0])[0]["expert_start"])
            res["controls"].extend(run_region(
                "control", "ws_full",
                lambda x_, tw_, tid_, w_: W.combine(ws_k(*W.wstat_inputs(x_, tw_, tid_, w_, es0, P)), T, H)
                .to(torch.bfloat16), full_sets, [dict(lab, impl="ws_full") for lab in labels], a.iters))
            save()
        except Exception as e:  # noqa: BLE001
            res["errors"].append(f"controls: {type(e).__name__}: {str(e)[-1500:]}")
            traceback.print_exc()
            if FATAL.search(str(e)):
                fatal_exit("controls", e)

    # ---- (c) contention: es_dr on the chip's 4 logical cores at once
    if "contention" not in skip and ok("es_dr") and (layers[0], "random") in es_args:
        con = res["contention"]
        con["cores"] = chip
        procs = {}
        sync = Path(tempfile.mkdtemp(prefix="esplit_sync_", dir=os.environ.get("TMPDIR", "/tmp")))
        try:
            wd.step("contention: parent output")
            kern = E._KERNELS["es_dr"][E.NPROG]
            f = rt.compile(lambda *o: kern(*o)[0])
            args = es_args[(layers[0], "random")]
            torch.save(f(*args).cpu(), sync / "ref.pt")
            env = dict(os.environ)
            env.pop("NEURON_RT_ROOT_COMM_ID", None)
            for c in chip[1:]:
                env_c = dict(env, NEURON_RT_VISIBLE_CORES=str(c))
                log = open(out / f"contention_child_{c}.log", "w")  # noqa: SIM115 - closed with the process
                procs[c] = (subprocess.Popen([sys.executable, "-m", MODULE, "--contention-child",
                                              "--child-core", str(c), "--sync-dir", str(sync), "--model-dir",
                                              a.model_dir, "--layers", str(layers[0]), "--rank", str(a.rank),
                                              "--np-T", str(T), "--contention-s", str(a.contention_s),
                                              "--stall-s", str(a.stall_s), "--go-timeout-s", str(a.go_timeout_s)],
                                             env=env_c, stdout=log, stderr=subprocess.STDOUT), log)
            t0, ready = time.time(), set()
            while len(ready) < len(procs) and time.time() - t0 < a.go_timeout_s - 60:
                for c, (pr, _) in procs.items():
                    if c not in ready and ((sync / f"ready_{c}").exists() or pr.poll() is not None):
                        ready.add(c)
                        wd.step(f"contention: child {c} ready")
                time.sleep(0.5)
            live = [c for c in procs if (sync / f"ready_{c}").exists()
                    and (sync / f"ready_{c}").read_text().strip() == "1"]
            con["children_ready"] = live
            for _ in range(3):
                y = f(*args)
            rt.wait(y)
            wd.step("contention: go")
            (sync / "go").write_text("1")
            con["parent"] = dict(core=core, **_profile_calls(rt, f, args, a.contention_s))
            for c, (pr, log) in procs.items():
                try:
                    pr.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    pr.kill()
                log.close()
                p = sync / f"child_{c}.json"
                con[f"child_{c}"] = json.loads(p.read_text()) if p.exists() else {"error": f"exit {pr.returncode}"}
                if not con[f"child_{c}"].get("bitwise_equal_to_parent", True) or "error" in con[f"child_{c}"]:
                    failed[f"contention_child_{c}"] = con[f"child_{c}"].get("error", "no result")
            per = [con["parent"]] + [con[f"child_{c}"] for c in live if con[f"child_{c}"].get("ok")]
            con["n_concurrent"] = len(per)
            con["window_overlap_s"] = round(min(r["wall_end"] for r in per) - max(r["wall_start"] for r in per), 3)
            solo = next((r["device_us"] for r in res["kernels"] if r["variant"] == "es_dr"
                         and r["layer"] == layers[0] and r["routing"] == "random"), None)
            con["solo_us"] = solo
            con["per_core_us"] = [r["device_us"] for r in per]
            if solo:
                con["max_over_solo"] = round(max(con["per_core_us"]) / solo, 4)
        except Exception as e:  # noqa: BLE001
            res["errors"].append(f"contention: {type(e).__name__}: {str(e)[-1500:]}")
            traceback.print_exc()
            for pr, log in procs.values():
                if pr.poll() is None:
                    pr.kill()
        save()

    # ---- summary
    wd.step("summary")

    def summarize():
        kr = {(r["variant"], r["layer"], r["routing"]): r for r in res["kernels"] if "device_us" in r}
        ctl = {(r["impl"], r["layer"], r["routing"]): r for r in res["controls"] if "device_us" in r}
        tb = {(r["variant"], r["layer"], r["routing"]): r for r in res["tables"]}
        per_set = {}
        for L_, r in sets:
            e = {v: kr[(v, L_, r)]["device_us"] for v in (*ES_CORRECT, *ES_ABL) if (v, L_, r) in kr}
            e.update({k: ctl[(k, L_, r)]["device_us"] for k in ("ws_k_raw", "ws_k_comb", "ws_full")
                      if (k, L_, r) in ctl})
            t = tb.get(("es_dr", L_, r))
            if t:
                byt = [b["total"] for b in t["bytes_per_program"]]
                e["es_dr_mb_per_program_derived"] = [round(b / 1e6, 1) for b in byt]
                for v in ("es_dma", "es_dr", "es_dr_sa"):
                    if (v, L_, r) in kr:
                        e[f"{v}_gbps_per_program_derived"] = [round(b / (1e3 * kr[(v, L_, r)]["device_us"]), 1)
                                                              for b in byt]
                if ("es_dma_w", L_, r) in kr:
                    wb = [b["weights"] for b in t["bytes_per_program"]]
                    e["es_dma_w_gbps_per_program_derived"] = [round(b / (1e3 * kr[("es_dma_w", L_, r)]["device_us"]),
                                                                    1) for b in wb]
                e["tables"] = {k: t[k] for k in ("ntrip", "positions", "units", "null_units", "blocks",
                                                 "null_blocks", "pad_rows", "s_blocks", "m_blocks", "experts",
                                                 "zero_tiles", "phase2_tiles", "phase2_gathers", "stage_blocks",
                                                 "stage_nmb", "split_experts", "local_assignments", "multi_tokens",
                                                 "build_ms")}
            for k in ("ws_k_comb", "ws_full"):
                if "es_dr" in e and k in e:
                    e[f"es_dr_over_{k}"] = round(e["es_dr"] / e[k], 4)
            if "es_dr" in e and "es_when" in e and t:
                e["when_cost_us_per_loop_derived"] = round((e["es_when"] - e["es_dr"]) / (6 * t["positions"]), 3)
            per_set[f"T={T} L{L_} {r}"] = e
        L1 = layers[0]
        d_r, d_t = (kr.get(("es_dr", L1, r), {}).get("device_us") for r in RT)
        verdict = None
        if d_r is not None and d_t is not None:
            verdict = ("kill" if d_r > KILL_US else "stretch" if d_r <= STRETCH_US and d_t <= GO_TEXT_US
                       else "go" if d_r <= GO_RANDOM_US and d_t <= GO_TEXT_US else "between")
        res["summary"] = dict(per_set=per_set, es_dr_L1_random_us=d_r, es_dr_L1_text_us=d_t, verdict=verdict,
                              lines=dict(go_random_us=GO_RANDOM_US, go_text_us=GO_TEXT_US, stretch_us=STRETCH_US,
                                         kill_random_us=KILL_US),
                              contention={k: res["contention"].get(k) for k in ("per_core_us", "solo_us",
                                                                                "max_over_solo", "n_concurrent",
                                                                                "window_overlap_s")},
                              self_test={k: v.get("passed") for k, v in res["self_test"].items()},
                              errors=len(res["errors"]))

    try:
        summarize()
    except Exception:  # noqa: BLE001 - the rows are saved; keep the exit status about the checks
        res["summary_error"] = traceback.format_exc()[-3000:]
        traceback.print_exc()
    save()
    print("SUMMARY " + json.dumps(res.get("summary")), flush=True)
    wd.step("done")
    if failed:
        print("SELF-TEST FAILED for " + ",".join(sorted(failed)), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
