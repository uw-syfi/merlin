"""Device-free compile gate of the P/D decode pool's verify iteration, region by region (glm-agentx-uc-c32 plan 54's,
e3431b7f, which reproduced j117's NCC_INLA001 on the CPU), with glm-agentx-uc-c64 plan 1's arms.

A standalone NKI build does not see a region's other ops, so a kernel can pass alone and fail in the served region. This
gate compiles the regions themselves with the engine's own compiler path, on the CPU. One case = ARM:B:C:RANK:
- ARM k3 / k1 / k1s: `k1_ladder.configs`' engine config (AGENTX_UC_C32_PD_D's layout, 150 pages, dsa_cp_fuse 2; 4 / 2 /
  2 verify rows per request; k1s: the split gather) for rank RANK of world 32, built by `engine.Engine` on device=meta
  with layers 0-6 and 43-44: the served segments KKK (first), DKKK (middle: layers 7-42 run the same NEFF) and DK
  (last); with "l4" appended (k3l4, k1l4; glm-agentx-uc-c64 plan 1 step 2a): that arm at dsa_cp_fuse 4 with the NKI
  combine at AGENTX_UC_C64_PD_D's buckets, "l4n" / "l4x": with the NKI / XLA combine whatever the bucket;
  k2l4* (plan 14): AGENTX_UC_C64_K2_PD_D's config (3 rows per request, 24 rows, the vocab-parallel head) likewise;
  k3srv: AGENTX_UC_C64_PD_D's config as served; c32n / c32x (bench/step_probe.py --study c32): the same with 8 and 16 rows
  per DP group and the NKI / XLA combine at the case's bucket; c32q: c32n with bench/dsa_qlat.py's DSA site;
- one `eng.spec_launch(dpool.iter_plan(ecfg, B, C, "warm"))`: spec_prep, the three decode blocks, the head, combine, the
  MTP passes and spec_next, each lowered and compiled to a NEFF (compile_only, lite_compile_only, native_precompile; no
  NRT), with the served TP8 / world-32 collectives on fake process groups.
Each case runs in its own process with every cache, temp and debug directory under its case directory.

The scan of each module's neuronx-cc log: the NCC_ codes; per core the SB allocator's iterations and every NKI-kernel
memloc placed in the pinned ranges (j117's failure mode); the SB spill counts; NKI-kernel memloc spill / reload
instructions. A case passes when every region compiled, with no NCC_ code, no kernel memloc in a pinned range and 0
kernel spills (XLA tensors' SB spills are reported, not gated).

Run it in the task image with a scratch directory mounted at /vibesys/cache (never the jobs' cache) and the model at
/model, e.g.

    python -m merlin.serving.glm5_flash.bench.block_gate --cases k1:24:786432:0,k3:24:786432:0 --workdir <dir>

Plan 14 (j25): a case also needs every module free of cross-core reads that no CoreBarrier puts after the write
("barriers"; bench/barrier_scan.py).

--form xh | bf (arm k3srv): the decode blocks in a timing-only form of bench/step_forms.py.
--only <prefixes> (exploration): compile only the regions whose names start with one of them, the others eager on meta.
Region-level perf-sim: --cc-flags "--logfile-verbose=info --internal-backend-options=--enable-perf-sim".
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from merlin.serving.glm5_flash.bench import barrier_scan

PROFILE = "AGENTX_UC_C32_PD_D"
WORLD = 32
ARMS = ("k3", "k1", "k1s")
L4 = {f"{a}l4{c}": (a, c) for a in ("k3", "k1", "k2") for c in ("", "n", "x")}  # arm -> (its config, the combine)
K3 = {"k3srv": "", "c32n": "n", "c32x": "x", "c32q": "n"}  # arm -> the combine (`k3_config`)
LAYERS = (0, 1, 2, 3, 4, 5, 6, 43, 44)  # the served segments: KKK (first), DKKK (middle), DK (last)
MODULE = "merlin.serving.glm5_flash.bench.block_gate"


def gate_env(case_dir: Path, cc_flags: str, workers: int) -> dict:
    """The child's environment: every cache / temp / debug dir under case_dir, the caches off, a device-free trn2 LNC2
    compile."""
    c = case_dir / "cache"
    dirs = {"HOME": "home", "TMPDIR": "tmp", "NEURON_LIBTORCH_CACHE_ROOT": "libtorch",
            "NEURON_COMPILE_CACHE_URL": "compile", "TORCH_NEURONX_NEFF_CACHE_DIR": "neff",
            "TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR": "neff-locks", "NKI_COMPILE_CACHE_URL": "nki",
            "NKI_TRACE_CACHE_URL": "nki-trace", "TORCH_NEURONX_HLO_CACHE_DIR": "hlo",
            "TORCH_NEURONX_DEBUG_DIR": "debug", "NEURON_LIBTORCH_COMPILE_LEDGER_DIR": "ledger"}
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NKI_SIMULATOR", "GLM_", "VLLM_CACHE_ROOT"))}
    for k, sub in dirs.items():
        (c / sub).mkdir(parents=True, exist_ok=True)
        env[k] = str(c / sub)
    env.update(NEURON_RT_FAKE_INSTANCE_TYPE="trn2.48xlarge", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS="1",
               NEURON_LIBTORCH_DISABLE_COMPILE_CACHE="1", NKI_DISABLE_COMPILE_CACHE="1",
               NEURON_LIBTORCH_PARALLEL_COMPILE_WORKERS=str(workers), GLM_PROFILE=PROFILE, PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (barrier_scan.keep_dir(case_dir / "site"), env.get("PYTHONPATH"))))
    if cc_flags:
        env["NEURON_CC_FLAGS"] = cc_flags
    return env


def l4_config(ecfg, combine: str, B: int, C: int, served: tuple):
    """An arm's config at level 4: "" the profile's combine buckets `served`, "n" the program at (B, C), "x" none."""
    import dataclasses

    return dataclasses.replace(ecfg, dsa_cp_fuse=4, dsa_cp_combine="nki",
                               dsa_cp_combine_buckets={"": tuple(served), "n": ((B, C),), "x": ()}[combine])


def k2_config(S):
    """The k 2 decode pool's served engine config (`settings.K2_PROFILES`)."""
    mtp, S.MTP_K = S.MTP_K, 2  # (`engine_config` reads the deployment's k: GLM_MTP is PROFILE's here)
    try:
        return S.engine_config(prof=S.PROFILES[S.K2_PROFILES[2]])
    finally:
        S.MTP_K = mtp


def k3_config(S, arm: str, B: int, C: int):
    """The k 3 decode pool's served engine config; the c32 arms: with 8 and 16 rows, the combine as `l4_config`'s."""
    import dataclasses

    mtp, S.MTP_K = S.MTP_K, 3
    try:
        ecfg = S.engine_config(prof=S.PROFILES["AGENTX_UC_C64_PD_D"])
    finally:
        S.MTP_K = mtp
    if arm == "k3srv":
        return ecfg
    return dataclasses.replace(ecfg, spec_rows=(8, 16), dsa_cp_fuse_rows=(8, 16),
                               dsa_cp_combine_buckets=((B, C),) if K3[arm] == "n" else ())


# ---------------------------------------------------------------------------------------------------------- child


def child(arm: str, B: int, C: int, rank: int, only: tuple = (), sched: str = "", form: str = "") -> dict:
    import dataclasses

    import torch
    import torch.distributed as dist
    import torch.testing._internal.distributed.fake_pg as fake_pg

    dist.init_process_group("fake", store=fake_pg.FakeStore(), rank=rank, world_size=WORLD)
    import libtorch_neuronx_lite  # noqa: F401
    from libtorch_neuronx_lite._compiler.compiler import CompileOptions, compile_only
    from libtorch_neuronx_lite.compile.lite_compile_only import lite_compile_only
    from libtorch_neuronx_lite.compile.native_backend import native_precompile

    from merlin.serving.glm5_flash.service import settings as S

    mtp = S.apply_profile_mtp(PROFILE)
    from merlin.serving.glm5_flash.bench import dpool as DPL
    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.bench import k1_ladder as KL
    from merlin.serving.glm5_flash.neuron.ops import moe

    def make_groups(world, tp, rank_):  # engine.make_groups on the fake backend: the same cells, the same registration
        from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh

        mesh = [list(range(g * tp, (g + 1) * tp)) for g in range(world // tp)]
        mine = None
        for cell in mesh:
            pg = dist.new_group(cell, backend="fake")
            if rank_ in cell:
                register_mesh(pg.group_name, mesh)
                mine = pg
        return mine, dist.group.WORLD

    E.make_groups = make_groups
    ecfgs = KL.configs(S.engine_config())
    if arm.startswith("k2"):  # plan 14: the k 2 pool's config on the same layout
        ecfgs["k2"] = k2_config(S)
    if arm in K3:
        ecfgs[arm] = k3_config(S, arm, B, C)
    if arm in L4:
        ecfgs[arm] = l4_config(ecfgs[L4[arm][0]], L4[arm][1], B, C, S.AGENTX_UC_C64_PD_D_CP_COMBINE_BUCKETS)
    if sched:
        from merlin.serving.glm5_flash.neuron.ops import dsa_cp_site_r2n2_nki as SN
        from merlin.serving.glm5_flash.neuron.ops import dsa_cp_site_r2n3_nki as SN3

        for at, base in ((SN.SCHED_N2_AT, SN.SCHED_N2), (SN3.SCHED_N3_AT, SN3.SCHED_N3)):
            at.clear()
            base.update(json.loads(sched))
    ecfg = ecfgs[arm]
    if arm == "c32q":
        from merlin.serving.glm5_flash.bench import dsa_qlat

        dsa_qlat.install()
    assert S.profile().name == PROFILE and ecfg.world == WORLD and B in ecfg.spec_rows and C in ecfg.spec_buckets, (
        S.profile().name, ecfg.spec_rows, ecfg.spec_buckets)
    t0 = time.time()
    eng = E.Engine(dataclasses.replace(ecfg, layers=LAYERS), rank, WORLD, device=torch.device("meta"),
                   log=lambda *x: print("[engine]", *x, flush=True), defer_pools=True)
    if arm not in L4 and arm not in K3:  # (level 4: the engine set the config's own level, rows and combine)
        KL.apply_switches(ecfgs)
    eng.alloc_pools()
    t_eng = time.time() - t0
    print(f"[gate] engine (meta) in {t_eng:.0f} s; MTP k {mtp} spec_n {ecfg.spec_n}; DECODE_LOCAL "
          f"{moe.DECODE_LOCAL!r}; layers {LAYERS}", flush=True)
    names = []
    orig = eng._compiled

    def compiled(name, fn):
        eager = bool(only) and not name.startswith(only)
        if name not in names:
            names.append(name)
            print(f"[gate] region {name}" + (" (eager on meta)" if eager else ""), flush=True)
        return fn if eager else orig(name, fn)

    eng._compiled = compiled
    if arm not in L4 and arm not in K3:
        KL.set_arm(eng, dict(ecfgs, **{arm: eng.ecfg}), arm)
    if form:
        from merlin.serving.glm5_flash.bench import step_forms

        step_forms.Forms(eng).use(form)
    t0 = time.time()
    with compile_only(CompileOptions(target="trn2", logical_nc="2")), lite_compile_only(), native_precompile():
        eng.spec_launch(DPL.iter_plan(ecfg, B, C, "warm", salt=0))
    return dict(engine_s=round(t_eng, 1), compile_s=round(time.time() - t0, 1), regions=names,
                decode_local=moe.DECODE_LOCAL, spec_n=ecfg.spec_n)


# ---------------------------------------------------------------------------------------------------------- parent


KERNEL_SPILL = re.compile(r"inst__(I-\d+-0):(_mem_[0-9_]+?)_(SpillSave|ReloadStore|Reload)\d*")
SB_SPILLS = re.compile(r"\((nc\d+)/sg\d+\) \[SB_Allocator\]:\s+SB spills = (\d+) tensors")
ALLOC = re.compile(r"\((nc\d+)/sg\d+\) \[SB_Allocator\]: (Start a (?:new|incremental) allocation iteration|Allocating "
                   r"(\S+) to \[(\d+),(\d+)\)x\[(\d+),(\d+)\)|No candidates found, spilling: (\S+)|"
                   r"Available free byte per partition:(\d+)|\s*\d+ pinned tensors will require about (\d+) "
                   r"bytes/partition)")
SCRATCH = re.compile(r"dynamic-dma-scratch-size-per-partition=(\d+)")
CODE = re.compile(r"\[(NCC_[A-Z]+\d+)\]")


def scan_log(path: Path) -> dict:
    """One module's neuronx-cc log -> its NCC_ codes, SB spill counts, NKI-kernel memloc spill instructions and, per core
    and SB allocation iteration, the placements, the spill decisions and every NKI-kernel memloc placed in the pinned
    ranges: below the dynamic-DMA scratch size or above the available bytes less the other pinned bytes."""
    rec = dict(log=str(path), bytes=path.stat().st_size, codes=[], sb_spills={}, kernel_spills={}, iterations={},
               pinned_hits=[])
    scratch, avail, pinned = None, {}, {}
    cur = {}
    with path.open(errors="replace") as fh:
        for ln in fh:
            for c in CODE.findall(ln):
                if c not in rec["codes"]:
                    rec["codes"].append(c)
            for m in KERNEL_SPILL.finditer(ln):
                k = f"{m.group(1)}:{m.group(2)}"
                rec["kernel_spills"][k] = rec["kernel_spills"].get(k, 0) + 1
            m = SB_SPILLS.search(ln)
            if m:
                rec["sb_spills"][m.group(1)] = rec["sb_spills"].get(m.group(1), 0) + int(m.group(2))
            if scratch is None:
                m = SCRATCH.search(ln)
                if m:
                    scratch = int(m.group(1))
            m = ALLOC.search(ln)
            if not m:
                continue
            core = m.group(1)
            if m.group(9):
                avail[core] = int(m.group(9))
            elif m.group(10):
                pinned[core] = int(m.group(10))
            elif m.group(2).startswith("Start"):
                its = rec["iterations"].setdefault(core, [])
                its.append(dict(placed=0, spill_decisions=0, kernel_in_pinned=0))
                cur[core] = its[-1]
            elif core in cur and m.group(3):
                it = cur[core]
                it["placed"] += 1
                lo, hi = int(m.group(4)), int(m.group(5))
                s = scratch if scratch is not None else 16384
                top = avail.get(core, 229376) - max(pinned.get(core, s + 8) - s, 0)
                if m.group(3).startswith("inst__") and (lo < s or hi > top):
                    it["kernel_in_pinned"] += 1
                    if len(rec["pinned_hits"]) < 32:
                        rec["pinned_hits"].append(dict(core=core, iteration=len(rec["iterations"][core]),
                                                       memloc=m.group(3), lo=lo, hi=hi, valid=[s, top]))
            elif core in cur and m.group(8):
                cur[core]["spill_decisions"] += 1
    rec["dma_scratch"] = scratch
    rec["kernel_spills_total"] = sum(rec["kernel_spills"].values())
    rec["kernel_in_pinned_total"] = sum(it["kernel_in_pinned"] for its in rec["iterations"].values() for it in its)
    return rec


def run_case(spec: str, workdir: Path, timeout: int, cc_flags: str, workers: int, only: str = "",
             tag: str = "", sched: str = "", form: str = "") -> dict:
    arm, B, C, rank = spec.split(":")
    assert arm in ARMS or arm in L4 or arm in K3, spec
    case_dir = workdir / (f"{arm}-B{B}-C{C}-r{rank}" + (f"-{tag}" if tag else ""))
    case_dir.mkdir(parents=True, exist_ok=True)
    env = gate_env(case_dir, cc_flags, workers)
    t0 = time.time()
    cmd = [sys.executable, "-B", "-m", MODULE, "--child", arm, B, C, rank] + (["--only", only] if only else [])
    cmd += ["--sched", sched] if sched else []
    cmd += ["--form", form] if form else []
    with open(case_dir / "stdout.txt", "w") as so, open(case_dir / "stderr.txt", "w") as se:
        try:
            rc = subprocess.run(cmd, cwd=case_dir, env=env, stdout=so, stderr=se, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    out = (case_dir / "stdout.txt").read_text(errors="replace")
    err = (case_dir / "stderr.txt").read_text(errors="replace")
    res = [ln for ln in out.splitlines() if ln.startswith("CHILD_RESULT ")]
    rec = dict(case=spec, only=only, tag=tag, arm=arm, B=int(B), C=int(C), rank=int(rank),
               wall_s=round(time.time() - t0, 1), returncode=rc, case_dir=str(case_dir),
               regions=[ln.split("region ", 1)[1] for ln in out.splitlines() if ln.startswith("[gate] region ")])
    if rc == 0 and res:
        rec.update(compiled=True, **json.loads(res[-1][len("CHILD_RESULT "):]))
    else:
        text = out + err
        msg = [ln.strip() for ln in text.splitlines() if "NCC_" in ln][:3] or text.strip().splitlines()[-3:]
        rec.update(compiled=False, error=[x[:700] for x in msg])
    mods = [scan_log(f) for f in sorted((case_dir / "cache").rglob("log-neuron-cc.txt"))]
    rec["modules"] = mods
    rec["codes"] = sorted({c for m in mods for c in m["codes"]} | set(CODE.findall(out + err)))
    rec["kernel_spills"] = sum(m["kernel_spills_total"] for m in mods)
    rec["kernel_in_pinned"] = sum(m["kernel_in_pinned_total"] for m in mods)
    sync = barrier_scan.scan_tree(case_dir)  # plan 14 (j25): one kept compiler directory per module
    rec["barriers"] = dict(modules=len(sync), reads=sum(x["reads"] for x in sync),
                           bad=[b for x in sync for b in x["bad"]])
    rec["ok"] = bool(rec["compiled"] and not rec["codes"] and not rec["kernel_spills"] and not rec["kernel_in_pinned"]
                     and len(sync) >= len(mods) and not rec["barriers"]["bad"])
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--child", nargs=4, metavar=("ARM", "B", "C", "RANK"), help=argparse.SUPPRESS)
    ap.add_argument("--cases", default="k1:24:786432:0", help="comma-separated ARM:B:C:RANK")
    ap.add_argument("--workdir", help="the case directories (required unless --child)")
    ap.add_argument("--out", default=None, help="JSON lines (default <workdir>/gate.jsonl)")
    ap.add_argument("--timeout", type=int, default=3 * 3600, help="per case (s)")
    ap.add_argument("--workers", type=int, default=2, help="NEURON_LIBTORCH_PARALLEL_COMPILE_WORKERS")
    ap.add_argument("--cc-flags", default="--logfile-verbose=debug", help="NEURON_CC_FLAGS of the compiles")
    ap.add_argument("--only", default="", help="exploration: compile only the regions whose names start with one of "
                    "these comma-separated prefixes; run the others eagerly on meta")
    ap.add_argument("--tag", default="", help="a suffix for the case directories")
    ap.add_argument("--sched", default="", help="exploration: JSON overrides of the r2n2 / r2n3 sites' schedules")
    ap.add_argument("--form", default="", choices=("", "xh", "bf"), help="a timing-only form of the decode blocks "
                    "(bench/step_forms.py): arm k3srv")
    a = ap.parse_args(argv)
    if a.child:
        arm, B, C, rank = a.child
        only = tuple(x for x in a.only.split(",") if x)
        print("CHILD_RESULT " + json.dumps(child(arm, int(B), int(C), int(rank), only, a.sched, a.form)),
              flush=True)
        return 0
    if not a.workdir:
        ap.error("--workdir is required")
    workdir = Path(a.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    out = Path(a.out or workdir / "gate.jsonl")
    bad = 0
    for spec in a.cases.split(","):
        rec = run_case(spec, workdir, a.timeout, a.cc_flags, a.workers, a.only, a.tag, a.sched, a.form)
        short = {k: rec.get(k) for k in ("case", "ok", "compiled", "codes", "kernel_spills", "kernel_in_pinned",
                                         "wall_s", "regions", "error")}
        short["sb_spills"] = [m["sb_spills"] for m in rec["modules"]]
        print(json.dumps(short), flush=True)
        with out.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        bad += not rec["ok"]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
