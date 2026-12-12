"""Device dry run of a serving profile's engine, without the service: the profile's ranks on the cores the job was
given (NEURON_RT_VISIBLE_CORES, as the service places them), each constructing its Engine and running the service's
warm-up sequence (the whole shape grid, the slot / bank copy regions, a slot reset), then timing a few single steps.
Per rank it prints one `DRYRUN {json}` line: construction and warm-up seconds, failed warm-up shapes, weight and pool
bytes, peak host memory (VmHWM, RssAnon) and the Neuron driver's device-memory counters of its logical core after
loading and after warm-up (LNC2: the core's two physical cores), i.e. what HBM is left for larger pools; per warm-up
shape and per timed step the core's peak and final device memory (sampled every 2 ms), so the largest shape's peak
sizes the pool. --prefill-sync times the prefill steps at each given Engine.prefill_sync_every (cost of waiting
more often against the activations it releases).

    python -m merlin.serving.qwen3_8_flash_next.neuron.engine.dryrun --profile AGENTX_2CHIP --synthetic

--synthetic: the engine reads a sparse all-zero stand-in of the FP8 checkpoint with its exact language-model layout
(synth_checkpoint.py), written under --synthetic-dir (prefer a disk-backed one): weight bytes, compiled graphs (the NEFF cache the service reuses)
and HBM use are the real ones; outputs, and routing-dependent step times, are not. Otherwise --model-dir (default the
profile's). Exits non-zero when a rank fails or a warm-up shape fails.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

SYSFS = "/sys/class/neuron_device/neuron{dev}/neuron_core{pc}/stats/memory_usage/device_mem"
TIMED = (("decode", 1, 2048), ("decode", 16, 2048), ("decode", 16, 131072), ("decode", 16, 262144),
         ("prefill", 2048, 65536), ("prefill", 512, 262144))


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
    """The logical core's device-memory total (both physical cores), sampled every `period` s in a thread: take()
    returns (peak since the previous take, current)."""

    def __init__(self, core: int, period: float = 0.002):
        pcs = (2 * (core % 4), 2 * (core % 4) + 1)
        self.paths = [p for p in (Path(SYSFS.format(dev=core // 4, pc=pc)) / "total" for pc in pcs) if p.is_file()]
        self.period, self.peak = period, self.read()
        threading.Thread(target=self._run, daemon=True).start()

    def read(self) -> int:
        return sum(int(p.read_text().split()[0]) for p in self.paths)

    def _run(self) -> None:
        while True:
            self.peak = max(self.peak, self.read())
            time.sleep(self.period)

    def take(self) -> tuple[int, int]:
        now = self.read()
        peak, self.peak = max(self.peak, now), now
        return peak, now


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


def rank_main(rank: int, world: int, a) -> None:
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    from .config import EngineConfig
    from .engine import Engine
    from .launch import barrier, logger
    from .state import BLOCK

    log = logger(rank)
    profile = PROFILES[a.profile]
    core = int(os.environ["NEURON_RT_VISIBLE_CORES"])
    row = dict(rank=rank, world=world, core=core, profile=a.profile, model_dir=a.model_dir)
    t0 = time.time()
    kw = dict(profile.engine_kwargs(), model_dir=a.model_dir)
    if a.num_blocks:
        kw["num_blocks"] = a.num_blocks
    ecfg = EngineConfig(**kw)
    eng = Engine(ecfg, rank, world, log=log)
    row.update(construct_s=round(time.time() - t0, 1), weight_bytes=eng.weight_bytes, pool_bytes=eng.pool_bytes,
               kv_layout=eng.kv_layout(), hbm_loaded=device_memory(core), host_loaded=host_memory())
    shapes = profile.warmup_shapes(BLOCK)
    failed, hbm_shapes = [], {}
    hbm = HbmPeak(core)
    hbm.take()

    def warm_log(*args):
        msg = " ".join(str(x) for x in args)
        if " FAILED (" in msg:
            failed.append(msg)
        if " warm" in msg:
            shape = msg.split(" warm", 1)[1].split(" ok")[0].split(" FAILED")[0].strip()
            hbm_shapes[shape] = hbm.take()
        log(msg)

    t1 = time.time()
    eng.warmup(shapes, log=warm_log)
    if profile.agentx:
        eng.warm_copy()
    for g in range(eng.n_groups):
        eng.release(eng.new_request(group=g, rid=-1 - g))
    barrier()
    row.update(warmup_s=round(time.time() - t1, 1), shapes=len(shapes), failed=failed, hbm_shapes=hbm_shapes,
               hbm_warm=device_memory(core), host_warm=host_memory())
    timed, hbm_timed = {}, {}
    warmed = {tuple(s[:3]) for s in shapes}
    syncs = [int(x) for x in a.prefill_sync.split(",")] if a.prefill_sync else [eng.prefill_sync_every]
    for phase, n, C in TIMED:
        if (phase, n, C) not in warmed:
            continue
        inp = eng.synthetic_inputs(phase, n, C)
        for sync in syncs if phase == "prefill" else [None]:
            if sync is not None:
                eng.prefill_sync_every = sync
            hbm.take()
            ms = []
            for _ in range(a.iters):
                t = time.perf_counter()
                rt.wait(eng.run_regions((phase, 1), inp)["next_ids"])
                ms.append((time.perf_counter() - t) * 1e3)
            key = f"{phase} n={n} C={C}" + (f" sync={sync}" if sync is not None else "")
            timed[key], hbm_timed[key] = round(statistics.median(ms), 2), hbm.take()
            barrier()
    row.update(step_ms=timed, hbm_timed=hbm_timed, hbm_end=device_memory(core))
    print("DRYRUN " + json.dumps(row), flush=True)
    if eng.weights["format"] == "fp8":  # raises with both values on a mismatch
        fp8_random_check(eng.weights["layers"][0]["moe"], eng.dev, log)
    barrier()
    if failed:
        raise SystemExit(f"rank {rank}: {len(failed)} warm-up shape(s) failed")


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
                    help="comma list of Engine.prefill_sync_every values to time the prefill steps at")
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
