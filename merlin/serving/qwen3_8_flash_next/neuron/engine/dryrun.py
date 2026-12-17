"""Device dry run of a serving profile's engine, without the service: the profile's ranks on the cores the job was
given (NEURON_RT_VISIBLE_CORES, as the service places them), each constructing its Engine and running the service's
warm-up sequence (the whole shape grid, the slot / bank copy regions, a slot reset), then timing a few single steps.
Every measurement is logged as soon as it is taken (a later failure keeps it), and per rank one `DRYRUN {json}` line
at the end collects them:
- construction and warm-up seconds, failed warm-up shapes, weight and pool bytes, peak host memory (VmHWM, RssAnon);
- the Neuron driver's device-memory counters of the rank's logical core (LNC2: its two physical cores) after loading
  and after warm-up, and per warm-up shape the peak and final total / tensor bytes (sampled every 2 ms) and what the
  shape's NEFFs added per category (code, constants, DMA rings, shared scratchpad, ...) and in loaded NEFFs;
- the device storages Python holds after construction and what the warm-up added to them (rank 0 lists them by
  name, shape and dtype; the sum against the driver's tensor bytes bounds what only the runtime holds);
- per timed step the median wall time and peak / final device memory; prefill steps at each --prefill-sync mode, in
  the order given (`N`: a wait every N regions, Engine.prefill_sync_every; `lagL`: after launching region k a wait
  on region k - L, Engine.prefill_wait_lag), each mode first traced region by region (peak and settled tensor
  bytes), then timed, then the tensor bytes left after its steps (what the runtime still holds shows as the excess
  over the first mode's), then one step from a zeroed scratch slot whose next ids and last-layer streams (sha256)
  must equal the first mode's bit for bit, then rank 0's NRT system profile of a few steps (device time per step);
- rank 0's NRT system profile (runtime system_profile only) of the PROFILED steps: device time per step and per
  region at the profile's granularity and at "mixer" granularity (attention and MoE in separate regions);
  --profiles served skips the mixer pass (no NEFFs beyond the served ones), --profiles none every profile.
--prefill-buckets replaces the profile's prefill buckets (e.g. to measure a 1024 chunk next to 2048).
--profile-grans picks the granularities of the PROFILED steps ("served", "mixer"; empty: none; overrides --profiles).
--extra phase:n:C[,...] warms and times shapes outside the profile's grid (e.g. prefill:1024:262144) after the
`DRYRUN` line, so their resident NEFFs change none of the sizing numbers above (one `EXTRA {json}` line each).

    python -m merlin.serving.qwen3_8_flash_next.neuron.engine.dryrun --profile AGENTX_2CHIP --synthetic

--synthetic: the engine reads a sparse all-zero stand-in of the FP8 checkpoint with its exact language-model layout
(synth_checkpoint.py), written under --synthetic-dir (prefer a disk-backed one): weight bytes, compiled graphs (the
NEFF cache the service reuses) and HBM use are the real ones; outputs, and routing-dependent step times, are not.
Otherwise --model-dir (default the profile's). Exits non-zero when a rank fails or a warm-up shape fails.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import re
import shutil
import statistics
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

SYSFS = "/sys/class/neuron_device/neuron{dev}/neuron_core{pc}/stats/memory_usage/device_mem"
# timed / profiled when the profile warms them (a shape the grid lacks is skipped, never compiled here)
TIMED = (("decode", 4, 16384), ("decode", 16, 16384), ("decode", 4, 131072), ("decode", 16, 131072),
         ("decode", 4, 262144), ("decode", 16, 262144),
         ("prefill", 1024, 16384), ("prefill", 1024, 65536), ("prefill", 2048, 65536), ("prefill", 512, 262144),
         ("prefill", 1024, 262144))
PROFILED = (("decode", 16, 131072), ("prefill", 1024, 65536), ("prefill", 2048, 65536))
MB = 1e6


PROBE_BYTES = 256 << 20


def sysfs_tensors() -> dict:
    """{(device, physical core): tensor bytes} of every core sysfs lists."""
    root = Path(SYSFS.split("/neuron{dev}")[0])
    out = {}
    for d in root.glob("neuron[0-9]*"):
        for c in d.glob("neuron_core[0-9]*"):
            try:
                out[(int(d.name[6:]), int(c.name[11:]))] = int(
                    (c / "stats/memory_usage/device_mem/tensors/total").read_text().split()[0])
            except (OSError, ValueError, IndexError):
                pass
    return out


def detect_core(dev, rank: int, world: int, barrier, nbytes: int = PROBE_BYTES) -> int | None:
    """The sysfs logical core (device * 4 + physical core // 2) holding this rank's tensors: the core whose tensor
    bytes grow by ~nbytes while this rank, alone (ranks take turns between barriers), holds an nbytes probe. The
    container's NEURON_RT_VISIBLE_CORES index need not be the sysfs one (a probe on visible core 0 grew another
    core's counters). None when no core grew."""
    import torch

    core = None
    for r in range(world):
        barrier()
        if r != rank:
            continue
        before = sysfs_tensors()
        probe = torch.ones(nbytes, dtype=torch.uint8).to(dev)
        probe.reshape(-1)[:1].cpu()
        after = sysfs_tensors()
        del probe
        grew = {k: v - before.get(k, 0) for k, v in after.items() if v - before.get(k, 0) >= 0.9 * nbytes}
        if grew:
            dv, pc = min(grew, key=lambda k: abs(grew[k] - nbytes))
            core = dv * 4 + pc // 2
    barrier()
    return core


def device_memory(core: int) -> dict:
    """{physical core: {category: bytes}} of logical core `core` (LNC2: physical cores 2 (core % 4) and + 1 of
    device core // 4); categories with a `total` (and the core's `peak`)."""
    out = {}
    for pc in (2 * (core % 4), 2 * (core % 4) + 1):
        d = Path(SYSFS.format(dev=core // 4, pc=pc))
        if not d.is_dir():
            continue
        row = {}
        for c in sorted(d.iterdir()):
            f = c / "total" if c.is_dir() else c
            if f.is_file():
                try:
                    row[c.name] = int(f.read_text().split()[0])
                except (OSError, ValueError, IndexError):
                    pass
        out[f"nc{pc}"] = row
    return out


class HbmPeak:
    """The logical core's device-memory total and tensor bytes (both physical cores), sampled every `period` s in a
    thread: take() returns (peak total, total, peak tensors, tensors) since the previous take."""

    def __init__(self, core: int, period: float = 0.002):
        dirs = [Path(SYSFS.format(dev=core // 4, pc=pc)) for pc in (2 * (core % 4), 2 * (core % 4) + 1)]
        self.paths = [(d / "total", d / "tensors" / "total") for d in dirs if (d / "total").is_file()]
        self.period, self.lock = period, threading.Lock()
        self.peak = self.read()
        threading.Thread(target=self._run, daemon=True).start()

    def read(self) -> tuple[int, int]:
        tot = ten = 0
        for a, b in self.paths:
            tot += int(a.read_text().split()[0])
            ten += int(b.read_text().split()[0])
        return tot, ten

    def _run(self) -> None:
        while True:
            try:
                now = self.read()
            except (OSError, ValueError, IndexError):  # a counter read mid-update: keep sampling
                now = (0, 0)
            with self.lock:
                self.peak = (max(self.peak[0], now[0]), max(self.peak[1], now[1]))
            time.sleep(self.period)

    def take(self) -> tuple[int, int, int, int]:
        now = self.read()
        with self.lock:
            peak, self.peak = self.peak, now
        return max(peak[0], now[0]), now[0], max(peak[1], now[1]), now[1]


def counters(core: int) -> dict:
    """Device-memory bytes per category summed over the logical core's physical cores, and `neffs`: the NEFFs loaded
    on its first physical core (model_load_count)."""
    out: dict = {}
    for row in device_memory(core).values():
        for k, v in row.items():
            out[k] = out.get(k, 0) + v
    f = Path(SYSFS.format(dev=core // 4, pc=2 * (core % 4))).parents[1] / "application/other_info/model_load_count"
    for kind in ("present", "total"):
        try:
            out[f"neffs_{kind}"] = int((f / kind).read_text().split()[0])
        except (OSError, ValueError, IndexError):
            pass
    return out


def delta_mb(a: dict, b: dict) -> dict:
    """Categories that changed from a to b, in MB (NEFF counts as counts)."""
    return {k: (v - a.get(k, 0)) if k.startswith("neffs") else round((v - a.get(k, 0)) / MB, 1)
            for k, v in b.items() if v != a.get(k, 0)}


def mb(*v) -> list[int]:
    return [round(x / MB) for x in v]


def storage_key(t) -> tuple[int, int] | None:
    """(data pointer, bytes) of a device tensor's storage; None for CPU tensors and for tensors without real device
    memory (compile-time fake / functional tensors: no storage, or a null pointer)."""
    try:
        if t.device.type == "cpu":
            return None
        st = t.untyped_storage()
        ptr = st.data_ptr()
        return (ptr, st.nbytes()) if ptr else None
    except Exception:  # noqa: BLE001 - tensor subclasses without a storage
        return None


def device_tensors(roots: dict, want=()) -> tuple[dict, dict]:
    """Device storages Python objects hold: ({(ptr, bytes): (name, shape, dtype)}, {key in want: one tensor}). name:
    the first path under `roots` (dicts, lists, tuples and merlin objects) that reaches the storage, else ''. Types
    are tested with type(o), never isinstance: the heap holds weakref proxies (a dead one raises on any access) and
    lazy modules (attribute access warns or imports)."""
    import torch

    named, seen = {}, set()

    def walk(o, path, depth):
        if id(o) in seen or depth > 8:
            return
        seen.add(id(o))
        t = type(o)
        if issubclass(t, torch.Tensor):
            key = storage_key(o)
            if key is not None:
                named.setdefault(key, path)
        elif issubclass(t, dict):
            for k, v in list(o.items()):
                walk(v, f"{path}.{k}", depth + 1)
        elif t in (list, tuple):
            if o and type(o[0]) in (int, float, str):
                return
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]", depth + 1)
        elif t.__module__.startswith("merlin.") and hasattr(o, "__dict__"):
            walk(vars(o), path, depth + 1)

    for k, v in roots.items():
        walk(v, k, 0)
    out, keep = {}, {}
    for o in gc.get_objects():
        if issubclass(type(o), torch.Tensor) and (key := storage_key(o)) is not None:
            if key not in out:
                out[key] = (named.get(key, ""), tuple(o.shape), str(o.dtype).replace("torch.", ""))
                if key in want:
                    keep[key] = o
    return out, keep


def _owner(d: dict, skip: set, depth: int = 3) -> str:
    """The object a dict belongs to, through up to `depth` enclosing dicts ('Type.key...')."""
    for o in gc.get_referrers(d):
        t = type(o)
        if id(o) in skip or t in (types.FrameType, types.CellType, list):
            continue
        if not issubclass(t, dict):
            return t.__name__
        if depth:
            return f"{_owner(o, skip, depth - 1)}.{next((k for k, v in o.items() if v is d), '?')}"
    return "dict"


def holder(t, skip: set) -> str:
    """What holds tensor t: 'Owner[key]' for a dict (Owner: the object the dict belongs to), 'Type.attr' for an
    object attribute, else the referrer's type."""
    for r in gc.get_referrers(t):
        rt_ = type(r)
        if id(r) in skip or rt_ in (types.FrameType, types.CellType):
            continue
        if issubclass(rt_, dict):
            return f"{_owner(r, skip)}[{next((k for k, v in r.items() if v is t), '?')}]"
        if not issubclass(rt_, (type, list, tuple)) and hasattr(r, "__dict__"):
            return f"{rt_.__name__}.{next((k for k, v in vars(r).items() if v is t), '?')}"
        return rt_.__name__
    return "?"


def tensor_groups(tensors: dict, top: int = 25) -> list:
    """[(name pattern, shape, dtype, count, MB)] largest first; layer numbers in names become '#'."""
    g: dict = {}
    for (_, nbytes), (name, shape, dtype) in tensors.items():
        k = (re.sub(r"\d+", "#", name), shape, dtype)
        c, b = g.get(k, (0, 0))
        g[k] = (c + 1, b + nbytes)
    rows = sorted(((k[0], list(k[1]), k[2], c, round(b / MB, 1)) for k, (c, b) in g.items()), key=lambda r: -r[4])
    return rows[:top]


def host_memory() -> dict:
    out = {}
    for line in open("/proc/self/status"):
        k, _, v = line.partition(":")
        if k in ("VmHWM", "VmRSS", "RssAnon", "RssFile", "RssShmem"):
            out[k] = int(v.split()[0]) * 1024
    return out


def fp8_random_check(w: dict, dev, log) -> None:
    """The FP8 dequant self-test (ops/moe.py) on random bytes and scales of the rank's expert shapes: with the
    synthetic checkpoint's zeros the engine's own startup self-test cannot tell a wrong byte interpretation."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8 as fp8_ops
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as moe_ops

    g = torch.Generator().manual_seed(0)
    r = {}
    for k in ("w_gu", "w_down"):
        b = torch.randint(0, 256, tuple(w[k].shape), dtype=torch.uint8, generator=g)
        b[(b & 0x7F) == 0x7F] = 0  # e4m3fn NaN bytes
        r[k] = fp8_ops.to_trn_e4m3(b, torch.ones(1))[0].to(dev)
        r[k + "_s"] = (torch.rand(tuple(w[k + "_s"].shape), generator=g) * 0.01 + 1e-4).to(torch.bfloat16).to(dev)
    moe_ops.fp8_self_test(r, dev, log=log)


def profiled(profile, a):
    """The profile with --prefill-buckets applied."""
    if not a.prefill_buckets:
        return profile
    return dataclasses.replace(profile, prefill_buckets=tuple(int(x) for x in a.prefill_buckets.split(",")))


def region_trace(eng, key, inp, hbm, wait) -> list:
    """One step of `key`: a ("start", ...) row, then per region (name, peak total, total, peak tensors, tensors) in
    bytes, taken by the engine's progress hook after the region's launch (and its wait, on a sync region)."""
    rows = [("start",) + hbm.take()]
    eng.progress = lambda name: rows.append((name,) + hbm.take())
    try:
        wait(eng.run_regions(key, inp)["next_ids"])
    finally:
        eng.progress = None
    rows.append(("end",) + hbm.take())  # after the step's last wait (lagged waits: after the drain), env dropped
    return rows


def forward_key(eng, phase: str, C: int) -> tuple:
    """The forward key the served step runs at (phase, C): the target prefill's is Engine.prefill_key(C) (plan 60:
    ("prefill", 1, "h2") where the union back runs in two key halves, the 262k bucket; its regions are the ones warm-up
    compiled), else (phase, 1). Timing ("prefill", 1) at 262k would time the masked scan the service no longer runs."""
    pk = getattr(eng, "prefill_key", None)
    return pk(C) if phase == "prefill" and callable(pk) else (phase, 1)


def prefill_modes(spec: str | None, every: int, lag: int) -> list[tuple[str, int, int]]:
    """--prefill-sync "1,lag2,lag4,1,2" -> [(label, prefill_sync_every, prefill_wait_lag)] in the given order; a
    repeated mode gets a "#i" suffix. None: the engine's own setting."""
    items = [x.strip() for x in spec.split(",") if x.strip()] if spec else [f"lag{lag}" if lag else str(every)]
    out, seen = [], {}
    for item in items:
        mode = (1, int(item[3:])) if item.startswith("lag") else (int(item), 0)
        assert mode[0] >= 1 and mode[1] >= 0, item
        label = f"lag={mode[1]}" if mode[1] else f"sync={mode[0]}"
        seen[label] = seen.get(label, 0) + 1
        out.append((label + (f" #{seen[label]}" if seen[label] > 1 else ""),) + mode)
    return out


def check_step(eng, key, inp, wait) -> dict:
    """One step of `key` from a zeroed scratch slot (slot 0, which synthetic inputs use; every step of a shape writes
    the same KV rows), keeping the last layer's streams: its next ids and the sha256 of the ids and streams bytes,
    which must not depend on how the step waits."""
    import hashlib

    import torch

    wait(eng._reset(eng._slot_pools, eng._h2d(torch.tensor([0], dtype=torch.int64))))
    names = (eng.last_layer, eng.hidden)
    env = eng.run_regions(key, inp, hold=names)
    ids = env["next_ids"].cpu()
    h, out = hashlib.sha256(), dict(ids=ids.reshape(-1).tolist()[:16])
    h.update(ids.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    for n in dict.fromkeys(names):
        if n in env and isinstance(env[n], torch.Tensor):
            t = env[n].cpu().contiguous()
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
            out[n] = dict(shape=list(t.shape), sum=float(t.double().sum()), abs_sum=float(t.double().abs().sum()))
    out["sha256"] = h.hexdigest()[:24]
    return out


def profile_step(eng, key, inp, iters: int, rank: int, wait) -> dict | None:
    """`iters` steps of `key` on every rank, rank 0 under the NRT system profile (runtime system_profile): its median
    device busy ms per step, per region (one NEFF execution per region launch) and per region part (embed, ple,
    attn, mlp, final). Returns the summary on rank 0, None elsewhere."""
    import torch

    from .profile import export_executions

    root = Path(tempfile.mkdtemp(prefix="dryprof_", dir=os.environ.get("TMPDIR", "/tmp")))
    prof = None
    if rank == 0:
        prof = torch.classes.neuron.Runtime()
        prof.start_profiling(str(root), ["system_profile"], [0], None, None)
    n0, walls = eng.launches, []
    for _ in range(iters):
        t = time.perf_counter()
        wait(eng.run_regions(key, inp)["next_ids"])
        walls.append((time.perf_counter() - t) * 1e3)
    if prof is None:
        return None
    prof.stop_profiling()
    regs = eng.regions(key)
    n = (eng.launches - n0) // iters
    out = dict(granularity=eng.ecfg.granularity, regions=len(regs), wall_ms=round(statistics.median(walls), 2))
    try:
        ex = export_executions(root)
        k = len(ex) // iters if ex and len(ex) % iters == 0 else 0
        out.update(executions=len(ex), launches=n * iters)
        if not k:
            out["step_device_ms"] = round(sum(b for _, _, b, _ in ex) / iters, 3)
        else:
            out["step_device_ms"] = round(statistics.median(
                sum(b for _, _, b, _ in ex[i * k:(i + 1) * k]) for i in range(iters)), 3)
            out["step_span_ms"] = round(statistics.median(ex[(i + 1) * k - 1][1] - ex[i * k][0]
                                                          for i in range(iters)), 3)
        if k == n == len(regs):  # one NEFF execution per region launch
            per = [statistics.median(ex[i * k + j][2] for i in range(iters)) for j in range(k)]
            parts, tmpl = {}, {}
            for r, ms in zip(regs, per):
                parts[r.stages[0].part] = parts.get(r.stages[0].part, 0.0) + ms
                tmpl[r.template] = tmpl.get(r.template, 0.0) + ms
            out.update(per_part_ms={p: round(v, 3) for p, v in parts.items()},
                       per_template_ms={t: round(v, 3) for t, v in sorted(tmpl.items(), key=lambda kv: -kv[1])},
                       per_region_ms=[[r.name, round(ms, 3)] for r, ms in zip(regs, per)])
    except Exception as e:  # noqa: BLE001 - the profile is a diagnostic: report it, keep the run
        out["error"] = str(e)[:300]
    shutil.rmtree(root, ignore_errors=True)
    return out


def rank_main(rank: int, world: int, a) -> None:
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    from .config import EngineConfig
    from .engine import Engine
    from .launch import barrier, logger
    from .state import BLOCK

    log = logger(rank)
    profile = profiled(PROFILES[a.profile], a)
    visible = int(os.environ["NEURON_RT_VISIBLE_CORES"])
    core = detect_core(rt.device(0), rank, world, barrier)
    log(f"[rank {rank}] sysfs core {core} (visible core {visible})")
    if core is None:
        raise SystemExit(f"rank {rank}: no sysfs core grew by the {PROBE_BYTES >> 20} MiB probe")
    row = dict(rank=rank, world=world, core=core, visible_core=visible, profile=a.profile, model_dir=a.model_dir,
               prefill_buckets=list(profile.prefill_buckets))
    t0 = time.time()
    kw = dict(profile.engine_kwargs(), model_dir=a.model_dir)
    if a.num_blocks:
        kw["num_blocks"] = a.num_blocks
    ecfg = EngineConfig(**kw)
    eng = Engine(ecfg, rank, world, log=log)
    row.update(construct_s=round(time.time() - t0, 1), weight_bytes=eng.weight_bytes, pool_bytes=eng.pool_bytes,
               kv_layout=eng.kv_layout(), hbm_loaded=device_memory(core), host_loaded=host_memory())
    hbm = HbmPeak(core)
    held0, _ = device_tensors({"eng": eng})
    py0, drv0 = sum(k[1] for k in held0), hbm.read()[1]
    log(f"[rank {rank}] loaded: device storages held by Python {py0 / MB:.0f} MB (driver tensors {drv0 / MB:.0f} MB), "
        f"host {mb(*host_memory().values())} MB {list(host_memory())}")
    if rank == 0:
        log("HELD_LOADED " + json.dumps(tensor_groups(held0)))

    shapes = profile.warmup_shapes(BLOCK)
    failed, failed_shapes, hbm_shapes, neff_shapes = [], set(), {}, {}
    hbm.take()
    last = counters(core)

    def warm_log(*args):
        nonlocal last
        msg = " ".join(str(x) for x in args)
        if " FAILED (" in msg:
            failed.append(msg)
            m = re.search(r" warm (\w+) n=(\d+) C=(\d+)", msg)
            if m:
                failed_shapes.add((m.group(1), int(m.group(2)), int(m.group(3))))
        if " warm" in msg:
            shape = msg.split(" warm", 1)[1].split(" ok")[0].split(" FAILED")[0].strip()
            hbm_shapes[shape] = h = hbm.take()
            now = counters(core)
            neff_shapes[shape] = d = delta_mb(last, now)
            last = now
            msg += (" | hbm MB peak/end total {}/{} tensors {}/{}".format(*mb(*h))
                    + " | added " + json.dumps({k: v for k, v in d.items() if k != "tensors"}))
        log(msg)

    t1 = time.time()
    eng.warmup(shapes, log=warm_log)
    if profile.agentx:  # as replica.warm_and_serve: the copy regions, then the host tier's (when on)
        eng.warm_copy()
        if hasattr(eng, "warm_host"):
            eng.warm_host()
    for g in range(eng.n_groups):
        eng.release(eng.new_request(group=g, rid=-1 - g))
    barrier()
    host_warm = host_memory()
    held1, _ = device_tensors({"eng": eng})
    new = {k: v for k, v in held1.items() if k not in held0}
    gone = sum(k[1] for k in held0 if k not in held1)
    py1, drv1 = sum(k[1] for k in held1), hbm.read()[1]
    row.update(warmup_s=round(time.time() - t1, 1), shapes=len(shapes), failed=failed, hbm_shapes=hbm_shapes,
               neff_shapes=neff_shapes, hbm_warm=device_memory(core), host_warm=host_warm,
               held_mb=dict(loaded=round(py0 / MB), warm=round(py1 / MB), new=round(sum(k[1] for k in new) / MB),
                            gone=round(gone / MB), driver_loaded=round(drv0 / MB), driver_warm=round(drv1 / MB)))
    cnt = {k: v if k.startswith("neffs") else round(v / MB) for k, v in counters(core).items()}
    log(f"[rank {rank}] warm: host VmHWM {host_warm.get('VmHWM', 0) / MB:.0f} MB RssAnon "
        f"{host_warm.get('RssAnon', 0) / MB:.0f} MB; device storages held by Python {py1 / MB:.0f} MB "
        f"(+{sum(k[1] for k in new) / MB:.0f} new, -{gone / MB:.0f} freed), driver tensors {drv1 / MB:.0f} MB; "
        f"counters MB {json.dumps(cnt)}")
    if rank == 0:
        groups = tensor_groups(new)
        big = sorted((k for k, v in new.items() if not v[0]), key=lambda k: -k[1])[:10]
        _, objs = device_tensors({}, want=set(big))
        skip = {id(objs)}
        owners = [[list(new[k][1]), new[k][2], round(k[1] / MB, 1), holder(objs[k], skip)] for k in big if k in objs]
        del objs
        log("HELD_NEW " + json.dumps(dict(groups=groups, unnamed_largest=owners)))
    del held0, held1, new

    timed, hbm_timed, traces, checks, device, held = {}, {}, {}, {}, {}, {}
    warmed = {tuple(s[:3]) for s in shapes} - failed_shapes  # a failed shape would fail its timed step too
    own_wait = (eng.prefill_sync_every, eng.prefill_wait_lag)  # the profile's: restored after the timed steps
    modes = prefill_modes(a.prefill_sync, *own_wait)
    def inputs(phase, n, C):
        """Synthetic step inputs, or None (logged) when the pool has fewer free blocks than C needs (same on every
        rank: the allocators are replicated)."""
        try:
            return eng.synthetic_inputs(phase, n, C)
        except ValueError as e:
            log(f"[rank {rank}] skip {phase} n={n} C={C}: {e}")
            return None

    for phase, n, C in TIMED:
        if (phase, n, C) not in warmed or (inp := inputs(phase, n, C)) is None:
            continue
        first = None  # the shape's first mode: its check and settled tensors are the reference
        fk = forward_key(eng, phase, C)  # the served forward (plan 60's split back at 262k)
        summary = []
        for mode in modes if phase == "prefill" else [None]:
            key = f"{phase} n={n} C={C}" + (f" {mode[0]}" if mode is not None else "")
            if mode is not None:
                eng.prefill_sync_every, eng.prefill_wait_lag = mode[1:]
                tr = region_trace(eng, fk, inp, hbm, rt.wait)
                pk = max(tr[1:], key=lambda r: r[3])
                st = max(tr[1:-1], key=lambda r: r[4])
                traces[key] = dict(start_tensors_mb=round(tr[0][4] / MB), peak_tensors_mb=round(pk[3] / MB),
                                   peak_at=pk[0], max_settled_mb=round(st[4] / MB), settled_at=st[0],
                                   last_region_mb=round(tr[-2][4] / MB), end_mb=round(tr[-1][4] / MB),
                                   peak_total_mb=round(max(r[1] for r in tr) / MB))
                log(f"[rank {rank}] trace {key}: " + json.dumps(traces[key]))
                if rank == 0:
                    log(f"REGIONS {key} " + json.dumps([[r[0]] + mb(r[3], r[4]) for r in tr]))
            hbm.take()
            ms = []
            for _ in range(a.iters):
                t = time.perf_counter()
                rt.wait(eng.run_regions(fk, inp)["next_ids"])
                ms.append((time.perf_counter() - t) * 1e3)
            timed[key], hbm_timed[key] = round(statistics.median(ms), 2), hbm.take()
            log(f"[rank {rank}] timed {key}: {timed[key]} ms (all {[round(x, 1) for x in ms]}), " +
                "hbm MB peak/end total {}/{} tensors {}/{}".format(*mb(*hbm_timed[key])))
            if mode is not None:
                after = hbm.read()[1]  # what the mode's steps left allocated (the env of every step dropped)
                chk = check_step(eng, fk, inp, rt.wait)
                if first is None:
                    first = dict(check=chk, after=after, key=key)
                chk["bitwise_vs_first"] = chk["sha256"] == first["check"]["sha256"] and \
                    chk["ids"] == first["check"]["ids"]
                checks[key] = chk
                held[key] = dict(after_mb=round(after / MB), over_first_mb=round((after - first["after"]) / MB))
                log(f"[rank {rank}] check {key}: " + json.dumps(dict(chk, **held[key])))
                barrier()
                res = profile_step(eng, fk, inp, a.iters, rank, rt.wait)
                if res is not None:  # rank 0
                    device[key] = {k: res.get(k) for k in ("wall_ms", "step_device_ms", "step_span_ms", "executions",
                                                           "launches", "per_part_ms", "error")}
                    dev_ms = res.get("step_device_ms")
                    summary.append(dict(mode=mode[0], wall_ms=timed[key], device_ms=dev_ms,
                                        wall_minus_device_ms=round(timed[key] - dev_ms, 2) if dev_ms else None,
                                        profiled_wall_ms=res.get("wall_ms"), span_ms=res.get("step_span_ms"),
                                        after_mb=held[key]["after_mb"], held_over_first_mb=held[key]["over_first_mb"],
                                        trace_start_mb=traces[key]["start_tensors_mb"],
                                        trace_peak_mb=traces[key]["peak_tensors_mb"],
                                        trace_end_mb=traces[key]["end_mb"], ids=chk["ids"][:4],
                                        sha256=chk["sha256"], bitwise_vs_first=chk["bitwise_vs_first"]))
            barrier()
        if summary:
            log(f"WAITMODES {phase} n={n} C={C} " + json.dumps(summary))
    eng.prefill_sync_every, eng.prefill_wait_lag = own_wait
    row.update(step_ms=timed, hbm_timed=hbm_timed, traces=traces, checks=checks, held=held, device=device,
               hbm_end=device_memory(core))
    mismatched = sorted(k for k, c in checks.items() if not c["bitwise_vs_first"])
    if mismatched:
        log(f"[rank {rank}] BITWISE MISMATCH against each shape's first mode: {mismatched}")

    profiles = {}
    served = (ecfg.granularity, getattr(ecfg, "decode_granularity", None))
    grans = {"served": served, "mixer": ("mixer", None)}
    pick = a.profile_grans if a.profile_grans is not None else \
        {"all": "served,mixer", "served": "served", "none": ""}[a.profiles]
    for gran, dec in [grans[g] for g in pick.split(",") if g]:
        if dec is None:
            eng.set_granularity(gran)
        else:  # the served pair: prefill at `granularity`, decode at `decode_granularity`
            eng.set_granularity(gran, decode=dec)
        for phase, n, C in PROFILED:
            if (phase, n, C) not in warmed or (inp := inputs(phase, n, C)) is None:
                continue
            t = time.time()
            fk = forward_key(eng, phase, C)
            rt.wait(eng.run_regions(fk, inp)["next_ids"])  # compiles the granularity's regions
            barrier()
            res = profile_step(eng, fk, inp, a.iters, rank, rt.wait)
            barrier()
            if res is not None:
                res["elapsed_s"] = round(time.time() - t, 1)  # compile + profile
                g = dec if dec is not None and phase == "decode" else gran
                key = f"{g} {phase} n={n} C={C}"
                profiles[key] = res
                log(f"PROFILE {key} " + json.dumps(res))
    row.update(profiles=profiles)
    print("DRYRUN " + json.dumps(row), flush=True)
    if served[1] is not None:  # back to the served granularities (the profiles left them at mixer)
        eng.set_granularity(*served)
    else:
        eng.set_granularity(served[0])
    for phase, n, C in extra_shapes(a.extra):  # outside the grid: last, so their NEFFs change no number above
        key = f"{phase} n={n} C={C}"
        res = dict(shape=key)
        try:
            hbm.take()
            t = time.time()
            eng.warmup([(phase, n, C)], log=log)
            res.update(warm_s=round(time.time() - t, 1), hbm_warm=mb(*hbm.take()))
            if (inp := inputs(phase, n, C)) is not None:
                ms = []
                for _ in range(a.iters):
                    t = time.perf_counter()
                    rt.wait(eng.run_regions(forward_key(eng, phase, C), inp)["next_ids"])
                    ms.append((time.perf_counter() - t) * 1e3)
                res.update(step_ms=round(statistics.median(ms), 2), step_ms_all=[round(x, 1) for x in ms],
                           hbm_timed=mb(*hbm.take()))
        except RuntimeError as e:  # reported, not fatal: the grid's numbers are already out
            res["error"] = str(e)[:300]
        log("EXTRA " + json.dumps(res))
        barrier()
    # after the extras, synthetic checkpoint only (raises with both values on a mismatch): with the real checkpoint
    # the engine's startup self-test already ran on its real bytes, and the random experts do not fit beside the
    # profile's full pool (j99 after the mixer profiles, j104 after the extras: allocation failure on every rank)
    if eng.weights["format"] == "fp8" and a.synthetic:
        fp8_random_check(eng.weights["layers"][0]["moe"], eng.dev, log)
    barrier()
    if failed:
        raise SystemExit(f"rank {rank}: {len(failed)} warm-up shape(s) failed")
    if mismatched:
        raise SystemExit(f"rank {rank}: ids or streams of {mismatched} differ from their shape's first wait mode")


def extra_shapes(spec: str | None) -> list[tuple[str, int, int]]:
    """--extra "prefill:1024:262144,decode:16:262144" -> [("prefill", 1024, 262144), ("decode", 16, 262144)]."""
    out = []
    for item in (spec or "").split(","):
        if item.strip():
            phase, n, C = item.strip().split(":")
            assert phase in ("prefill", "decode"), phase
            out.append((phase, int(n), int(C)))
    return out


def main(argv=None) -> int:
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES, comm_port, free_port, service_cores

    from .launch import spawn

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--profile", required=True, choices=sorted(PROFILES))
    ap.add_argument("--synthetic", action="store_true", help="a sparse all-zero stand-in of the FP8 checkpoint")
    ap.add_argument("--synthetic-dir", default=None,
                    help="where to write it (default: a new temp dir; on tmpfs the pages the ranks read are memory)")
    ap.add_argument("--model-dir", default=None, help="checkpoint directory (default: the profile's)")
    ap.add_argument("--iters", type=int, default=5, help="timed calls per step shape")
    ap.add_argument("--num-blocks", type=int, default=None,
                    help="QSA cache blocks per rank instead of the profile's (sizing the pool)")
    ap.add_argument("--prefill-sync", default=None,
                    help="comma list of prefill wait modes, timed in this order: N (Engine.prefill_sync_every N) or "
                         "lagL (Engine.prefill_wait_lag L), e.g. 1,lag2,lag4,lag8,1,2,1 (default: the profile's)")
    ap.add_argument("--profile-grans", default=None,
                    help="comma list of granularities to profile the PROFILED steps at: served, mixer (empty: none); "
                         "overrides --profiles")
    ap.add_argument("--extra", default=None,
                    help="comma list of phase:n:C shapes outside the profile's grid, warmed and timed after the "
                         "DRYRUN line (e.g. prefill:1024:262144)")
    ap.add_argument("--profiles", default="all", choices=("all", "served", "none"),
                    help="device profiles after the timed steps: the served granularities and mixer (all), the "
                         "served ones only (no new NEFFs), or none")
    ap.add_argument("--prefill-buckets", default=None,
                    help="comma list of prefill buckets replacing the profile's (e.g. 128,512,1024,2048)")
    a = ap.parse_args(argv)
    profile = PROFILES[a.profile]
    if a.synthetic:
        from .synth_checkpoint import write

        t = time.time()
        a.model_dir = str(write(Path(a.synthetic_dir or tempfile.mkdtemp(prefix="qfn-synth-")).resolve() / "ckpt"))
        print(f"synthetic checkpoint at {a.model_dir} ({time.time() - t:.0f}s)", flush=True)
    a.model_dir = a.model_dir or profile.model_dir
    cores = service_cores(profile.world)
    os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{comm_port(cores[0])}"
    port = free_port()
    print(f"dry run of {a.profile}: {profile.world} ranks on cores {cores[0]}-{cores[-1]}, model {a.model_dir}",
          flush=True)
    t = time.time()
    rc = spawn(rank_main, cores, port, a)
    print(f"dry run {'ok' if rc == 0 else f'FAILED (exit {rc})'} after {time.time() - t:.0f}s", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
