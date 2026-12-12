"""Device microbench of the AGENTX_2CHIP MoE region on the real FP8 checkpoint: the current path (the whole layer's
64 local experts dequantized in-graph every call + routed_auto) against `routed_fp8` (ops/moe.py: the FP8
active-expert kernel at decode, grouped dequant at prefill), one EP8 rank's experts, one LNC2 core.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 --out $VIBESYS_ARTIFACTS_DIR

Region = `moe.moe_block` (router + routed + shared expert of one rank, before the world all-reduce) compiled as one
graph, rows x random N(0, 1) BF16, the layer's real router (near-uniform routing on random rows: an upper bound on the
distinct active experts of real traffic). Paths per row count T:
  current      moe_routed "auto" (routed_auto on the dequantized layer: torch_gather_w at T = 1, nki_tkg at
               2 <= T <= 10, routed_active up to 32, nki_cte_hybrid at 2048)
  sel_active   moe_routed "active" on the dequantized layer (the decode selection fix alone, T in 2..32)
  new          moe_routed "fp8" (T <= 64: the FP8 kernel; prefill: grouped dequant, moe.fp8_prefill_groups(T))
  new_g<k>     prefill: grouped dequant with k groups (default k = 2, 8)
Per (path, T): device time (runtime.device_bench: NRT system profile, no device profile), wall-clock latency, the
core's device-memory counters before and after compile + load + runs, and the peak total sampled every 2 ms
(engine/dryrun.HbmPeak); the new path's rel error against current on the same inputs; the active local experts.
Before any timing the startup self-test (`moe.fp8_routed_self_test`, rows --self-test-rows) runs on the same
weights and the process exits 1 on a mismatch. In the timing process every NEFF stays loaded (the shared scratchpad
only grows), so afterwards each measured region is loaded alone in a fresh child process on the second visible core
(`hbm_one`): its per-category counters (shared scratchpad, tensors, code) are that region's own requirement.
Safeguards: cwd in a fresh temp dir (neuronx-cc writes there), a watchdog exits 3 with all stacks when one step
makes no progress for --stall-s, the core pinned to the first visible one with a local NEURON_RT_ROOT_COMM_ID per
process. Output: moe_fp8_bench.json (+ one JSON line per measurement on stdout).
"""

from __future__ import annotations

import argparse
import faulthandler
import hashlib
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[1]
KERNEL_FILES = ("ops/moe_active_fp8_nki.py", "ops/moe.py", "ops/moe_active_nki.py", "ops/fp8.py")


class Watchdog:
    """Exits the process (code 3) when no step completes for `stall_s` seconds; prints the step and all stacks."""

    def __init__(self, stall_s: float, out: Path):
        self.stall_s, self.out = stall_s, out
        self.label, self.t = "start", time.time()
        threading.Thread(target=self._run, daemon=True).start()

    def step(self, label: str):
        self.label, self.t = label, time.time()
        print(f"[step] {label}", flush=True)

    def _run(self):
        while True:
            time.sleep(10)
            idle = time.time() - self.t
            if idle > self.stall_s:
                msg = f"STALL: no progress for {idle:.0f} s (limit {self.stall_s:.0f} s) at step: {self.label}"
                print(msg, flush=True)
                try:
                    (self.out / "moe_fp8_stall.txt").write_text(msg + "\n")
                except OSError:
                    pass
                faulthandler.dump_traceback(all_threads=True)
                os._exit(3)


def load_moe(model_dir: str, layer: int, rank: int, world: int = 8, ep: int = 8) -> dict:
    """One EP rank's MoE weights of `layer` on the host as the engine shards them (weights.shard_moe_sliced): FP8
    experts [expert_start, expert_start + 512 / ep) in the contiguous layout with the checkpoint's router."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.weights import Fp8Checkpoint, shard_moe_sliced
    from merlin.serving.qwen3_8_flash_next.reference.weights import TEXT_PREFIX

    ck = Fp8Checkpoint(model_dir)
    EL = 512 // ep
    e0 = (rank // (world // ep)) * EL
    ck.expert_rows = list(range(e0, e0 + EL))
    P = f"{TEXT_PREFIX}layers.{layer}."
    bf = torch.bfloat16
    m = {"gate": ck.get(P + "mlp.gate.weight", bf), "gate_up": ck.get(P + "mlp.experts.gate_up_proj"),
         "down": ck.get(P + "mlp.experts.down_proj"), "sh_gate": ck.get(P + "mlp.shared_expert.gate_proj.weight", bf),
         "sh_up": ck.get(P + "mlp.shared_expert.up_proj.weight", bf),
         "sh_down": ck.get(P + "mlp.shared_expert.down_proj.weight", bf),
         "sh_gate_w": ck.get(P + "mlp.shared_expert_gate.weight", bf)}
    return shard_moe_sliced(m, rank, world, ep)


SYSFS_ROOT = Path("/sys/class/neuron_device")
PROBE_BYTES = 768 << 20


def sysfs_tensors() -> dict:
    """{(device, physical core): tensor bytes} of every core the driver's sysfs shows."""
    out = {}
    for d in SYSFS_ROOT.glob("neuron[0-9]*"):
        for pc in range(8):
            f = d / f"neuron_core{pc}/stats/memory_usage/device_mem/tensors/total"
            try:
                out[(int(d.name[6:]), pc)] = int(f.read_text().split()[0])
            except (OSError, ValueError, IndexError):
                pass
    return out


def detect_sysfs_core(dev, nbytes: int = PROBE_BYTES) -> tuple[int | None, dict]:
    """The logical core (sysfs numbering: device * 4 + physical core // 2) that holds this process's tensors: the
    core whose tensor bytes grow by ~nbytes while this process allocates an nbytes probe. The process's own
    NEURON_RT_VISIBLE_CORES index need not be the sysfs one (j79 read an idle device's counters through it)."""
    before = sysfs_tensors()
    probe = torch.ones(nbytes, dtype=torch.uint8).to(dev)
    probe.reshape(-1)[:1].cpu()
    after = sysfs_tensors()
    del probe
    grew = {k: after[k] - before.get(k, 0) for k in after if after[k] - before.get(k, 0) >= 0.9 * nbytes}
    info = {"probe_bytes": nbytes, "grew": {f"neuron{k[0]}/nc{k[1]}": v for k, v in grew.items()},
            "n_sysfs_cores": len(after)}
    if not grew:
        return None, info
    dv, pc = min(grew, key=lambda k: abs(grew[k] - nbytes))
    return dv * 4 + pc // 2, info


def register_groups(M, groups: str):
    """moe_routed "fp8_g<k>": routed_fp8_grouped with k groups at every T (FP8-native)."""
    for k in (int(g) for g in groups.split(",") if g):
        def grouped(x, tw, tid, w_gu, w_down=None, expert_start=0, k=k):
            return M.routed_fp8_grouped(x, tw, tid, w_gu, expert_start, groups=k)

        grouped.fp8_native = True
        M.IMPLS["routed_experts"][f"fp8_g{k}"] = grouped


def device_weights(M, host: dict, dev) -> dict:
    w = M.to_device(host, dev)
    w["expert_start"] = torch.tensor([host["expert_start"]], dtype=torch.int64).to(dev)
    return {k: v for k, v in w.items() if isinstance(v, torch.Tensor)}


def region(rt, M, routed: str):
    return rt.compile(lambda x, w: M.moe_block(x, w, "torch_topk_first", routed, "torch"))


def hbm_one(a, core: int) -> dict:
    """In a fresh process: the core's device-memory counters (per category, e.g. the shared scratchpad) with only
    this layer's weights and ONE region (moe_routed a.hbm_one = "<routed>:<T>") loaded and run once, so the counters
    are that NEFF's own requirement (in the timing process every earlier NEFF stays loaded)."""
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine.dryrun import HbmPeak, counters
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M

    routed, T = a.hbm_one.split(":")
    register_groups(M, a.groups)
    host = load_moe(a.model_dir, a.layer, a.rank)
    dev = rt.device(0)
    vis_core = core
    core, det = detect_sysfs_core(dev)
    if core is None:
        return dict(routed=routed, T=int(T), visible_core=vis_core, error="sysfs core not found", detect=det)
    hbm = HbmPeak(core)
    c_empty = counters(core)
    w = device_weights(M, host, dev)
    c_w = counters(core)
    hbm.take()
    x = torch.randn(int(T), host["gate"].shape[1], generator=torch.Generator().manual_seed(int(T)))
    t0 = time.time()
    y = region(rt, M, routed)(x.to(torch.bfloat16).to(dev), w)
    rt.wait(y)
    pk = hbm.take()
    c_run = counters(core)
    return dict(routed=routed, T=int(T), visible_core=vis_core, sysfs_core=core, secs=round(time.time() - t0, 1),
                empty=c_empty, weights=c_w,
                after_run=c_run, peak_total=pk[0], peak_tensors=pk[2],
                delta_vs_weights={k: c_run.get(k, 0) - c_w.get(k, 0) for k in c_run if c_run.get(k) != c_w.get(k)})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "."))
    ap.add_argument("--model-dir", default=os.environ.get("QWEN_MODEL_DIR", "/model"))
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--decode", default="1,4,8,16,64")
    ap.add_argument("--prefill", default="128,512,2048")
    ap.add_argument("--groups", default="2,8", help="extra grouped-dequant variants at prefill (new_g<k>)")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--prefill-iters", type=int, default=10)
    ap.add_argument("--self-test-rows", default="1,16,128,2048")
    ap.add_argument("--stall-s", type=float, default=1500.0)
    ap.add_argument("--hbm-one", default=None, help=argparse.SUPPRESS)  # "<routed>:<T>": child mode (hbm_one)
    ap.add_argument("--no-hbm-one", action="store_true", help="skip the per-NEFF device-memory children")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(tempfile.mkdtemp(prefix="moe_fp8_bench_"))  # neuronx-cc writes into its cwd: never the repo
    from merlin.serving.qwen3_8_flash_next.service.profiles import parse_cores

    vis_env = os.environ.get("NEURON_RT_VISIBLE_CORES")
    vis_all = parse_cores(vis_env or "0")
    core = vis_all[0]
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(core)
    with socket.socket() as sk:  # a local root comm ID per process (the children run beside the parent)
        sk.bind(("127.0.0.1", 0))
        os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{sk.getsockname()[1]}"
    if a.hbm_one:
        print("HBMONE " + json.dumps(hbm_one(a, core)), flush=True)
        return
    wd = Watchdog(a.stall_s, out)

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine.dryrun import HbmPeak, counters
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M

    res = {"env": rt.env_summary(), "visible_cores_env": vis_env, "core": core, "layer": a.layer, "rank": a.rank,
           "model_dir": a.model_dir,
           "sha256": {f: hashlib.sha256((SRC / f).read_bytes()).hexdigest() for f in KERNEL_FILES},
           "fp8_prefill_groups": M.FP8_PREFILL_GROUPS, "rows": [], "self_test": None, "errors": []}
    path = out / "moe_fp8_bench.json"

    def save():
        path.write_text(json.dumps(res, indent=1))

    save()
    wd.step("load weights")
    t0 = time.time()
    host = load_moe(a.model_dir, a.layer, a.rank)
    res["load_s"] = round(time.time() - t0, 1)
    dev = rt.device(0)
    scor, res["sysfs_detect"] = detect_sysfs_core(dev)
    res["sysfs_core"] = scor
    print(f"visible cores {vis_env!r}, this process on visible core {core}, sysfs core {scor} {res['sysfs_detect']}",
          flush=True)
    core = scor if scor is not None else core
    hbm = HbmPeak(core)
    res["hbm_empty"] = counters(core)
    w = device_weights(M, host, dev)
    res["hbm_weights"] = counters(core)
    res["expert_start"] = host["expert_start"]

    # ---- startup self-test of the new path, before any timing (raises with both values on a mismatch)
    wd.step("self-test")
    st_rows = tuple(int(t) for t in a.self_test_rows.split(","))
    hbm.take()
    try:
        res["self_test"] = {"rows": st_rows, "cases": M.fp8_routed_self_test(host, dev, rows=st_rows, log=print),
                            "passed": True}
    except Exception as e:  # noqa: BLE001 - record, then exit non-zero
        res["self_test"] = {"rows": st_rows, "passed": False, "error": f"{type(e).__name__}: {e}"}
        save()
        traceback.print_exc()
        print("SELF-TEST FAILED", flush=True)
        sys.exit(1)
    res["self_test"]["hbm_peak_total"] = hbm.take()[0]
    res["hbm_after_self_test"] = counters(core)  # the self-test keeps its device copies of the host weights here
    save()

    register_groups(M, a.groups)

    def active_count(x):
        tw, tid, _ = M.moe_router_torch_topk_first(x.cpu().float(), host["gate"].float())
        lid = tid - host["expert_start"]
        loc = (lid >= 0) & (lid < 512 // 8)
        return int(torch.unique(lid[loc]).numel()), int(loc.sum())

    shapes = [("decode", int(t)) for t in a.decode.split(",") if t] + \
             [("prefill", int(t)) for t in a.prefill.split(",") if t]
    for phase, T in shapes:
        g = torch.Generator().manual_seed(T)
        x = torch.randn(T, host["gate"].shape[1], generator=g).to(torch.bfloat16)
        n_act, n_loc = active_count(x)
        xd = x.to(dev)
        paths = ["current"]
        if phase == "decode" and 2 <= T <= 32:
            paths.append("sel_active")
        paths.append("new")
        if phase == "prefill":
            paths += [f"new_g{k}" for k in a.groups.split(",") if k]
        ref = None
        for name in paths:
            routed = {"current": "auto", "sel_active": "active", "new": "fp8"}.get(name, name.replace("new_", "fp8_"))
            iters = a.iters if phase == "decode" else a.prefill_iters
            row = dict(phase=phase, T=T, path=name, routed=routed, active_local_experts=n_act,
                       local_assignments=n_loc)
            try:
                wd.step(f"{phase} T={T} {name}: compile + load")
                hbm.take()
                c0 = counters(core)
                f = region(rt, M, routed)
                t1 = time.time()
                y = f(xd, w)
                rt.wait(y)
                row["compile_s"] = round(time.time() - t1, 1)
                yc = y.cpu().float()
                if ref is None:
                    ref = yc
                row["rel_vs_current"] = float((yc - ref).norm() / ref.norm().clamp_min(1e-30))
                row["finite"] = bool(torch.isfinite(yc).all())
                wd.step(f"{phase} T={T} {name}: timing")
                tm = rt.bench(f, xd, w, iters=iters)
                row.update(latency_ms=round(tm.latency_ms, 4), pipelined_ms=round(tm.pipelined_ms, 4))
                try:
                    db = rt.device_bench(f, xd, w, iters=iters)
                    row.update(device_ms=round(db["total_median_ms"], 4), device_p90_ms=round(db["p90_ms"], 4),
                               device_neffs=len(db["neffs"]))
                    shutil.rmtree(db["prof_dir"], ignore_errors=True)
                except Exception as e:  # noqa: BLE001 - keep the wall-clock row
                    row["device_error"] = f"{type(e).__name__}: {str(e)[-300:]}"
                pk, tot, pk_ten, ten = hbm.take()
                c1 = counters(core)
                row.update(hbm_before=c0.get("total"), hbm_after=c1.get("total"), hbm_peak=pk,
                           hbm_peak_over_before=pk - (c0.get("total") or 0),
                           hbm_tensors_peak_over_before=pk_ten - (c0.get("tensors") or 0),
                           hbm_delta={kk: c1.get(kk, 0) - c0.get(kk, 0) for kk in c1 if c1.get(kk) != c0.get(kk)})
            except Exception as e:  # noqa: BLE001 - keep the other rows
                row["error"] = f"{type(e).__name__}: {str(e)[-800:]}"
                res["errors"].append(row["error"])
                traceback.print_exc()
            res["rows"].append(row)
            print("MOEFP8 " + json.dumps(row), flush=True)
            save()
    # ---- per-NEFF device memory: each region alone in a fresh process on the second visible core
    res["hbm_one"] = []
    if not a.no_hbm_one and len(vis_all) > 1:
        import subprocess

        for r in [r for r in res["rows"] if "error" not in r]:
            wd.step(f"hbm-one {r['routed']} T={r['T']}")
            env = dict(os.environ, NEURON_RT_VISIBLE_CORES=str(vis_all[1]))
            env.pop("NEURON_RT_ROOT_COMM_ID", None)
            cmd = [sys.executable, "-m", "merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8", "--hbm-one",
                   f"{r['routed']}:{r['T']}", "--out", str(out), "--model-dir", a.model_dir, "--layer", str(a.layer),
                   "--rank", str(a.rank), "--groups", a.groups]
            try:
                p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.stall_s)
                line = next((ln for ln in p.stdout.splitlines() if ln.startswith("HBMONE ")), None)
                one = json.loads(line[7:]) if line else {"routed": r["routed"], "T": r["T"], "rc": p.returncode,
                                                         "tail": (p.stdout + p.stderr)[-1500:]}
            except subprocess.TimeoutExpired:
                one = {"routed": r["routed"], "T": r["T"], "error": "timeout"}
            one["path"], one["phase"] = r["path"], r["phase"]
            res["hbm_one"].append(one)
            print("HBMONE " + json.dumps({k: v for k, v in one.items() if k not in ("empty", "weights")}), flush=True)
            save()
    wd.step("done")
    bad = [r for r in res["rows"] if r["path"] != "current" and ("error" in r or not r.get("finite", False)
                                                                   or r.get("rel_vs_current", 1.0) > M_TOL)]
    res["summary"] = {f"{r['phase']} T={r['T']} {r['path']}": r.get("device_ms") for r in res["rows"]}
    save()
    print("SUMMARY " + json.dumps(res["summary"]), flush=True)
    if bad:
        print(f"FAILED rows: {[(r['T'], r['path'], r.get('error'), r.get('rel_vs_current')) for r in bad]}",
              flush=True)
        sys.exit(2)


M_TOL = 2e-2

if __name__ == "__main__":
    main()
