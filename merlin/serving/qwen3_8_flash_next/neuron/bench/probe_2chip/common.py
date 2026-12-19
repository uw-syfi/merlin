"""Helpers of the 2-chip probe: the job's cores, a heartbeat watchdog for SPMD rank groups, and result rows.

Rows are merlin/sim KernelRow-shaped dicts ({"kind", "impl", "args", "device_ms", "backend", "provenance", "meta"})
appended to JSONL files under the job's $VIBESYS_ARTIFACTS_DIR. `provenance` is filled with the job id when the rows
are imported (summarize.py); the raw rows carry the job's cores, host load and environment in `meta`.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import socket
import sys
import tempfile
import time
from pathlib import Path

CORES_PER_CHIP = 4  # LNC2 logical cores per Trainium2 chip


def parse_cores(text: str) -> list[int]:
    out: list[int] = []
    for part in str(text or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def job_cores(n: int) -> list[int]:
    """The first n cores of the job's grant (NEURON_RT_VISIBLE_CORES, the CLI's list), checked to fill whole chips."""
    cores = parse_cores(os.environ.get("NEURON_RT_VISIBLE_CORES", ""))
    if len(cores) < n:
        raise SystemExit(f"need {n} NeuronCores, NEURON_RT_VISIBLE_CORES={os.environ.get('NEURON_RT_VISIBLE_CORES')!r}")
    cores = sorted(cores)[:n]
    chips = chip_layout(cores)
    if n % CORES_PER_CHIP == 0 and any(v != CORES_PER_CHIP for v in chips.values()):
        print(f"WARNING: cores {cores} do not fill whole chips ({chips}); collective fabric labels are approximate",
              flush=True)
    return cores


def chip_layout(cores) -> dict[int, int]:
    d: dict[int, int] = {}
    for c in cores:
        d[c // CORES_PER_CHIP] = d.get(c // CORES_PER_CHIP, 0) + 1
    return d


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def out_dir() -> Path:
    d = Path(os.environ.get("VIBESYS_ARTIFACTS_DIR") or os.environ.get("PROBE_OUT") or "probe_out")
    d.mkdir(parents=True, exist_ok=True)
    return d


def fresh_tmp(prefix: str) -> str:
    """A new empty directory (neuronx-cc runs with its working directory there)."""
    root = os.environ.get("PROBE_TMP_ROOT") or tempfile.gettempdir()
    return tempfile.mkdtemp(prefix=prefix, dir=root)


_ENV_REDACT = ("TOKEN", "SECRET", "PASSWORD", "KEY")


def flashnext_env(env=None) -> dict[str, str]:
    src = os.environ if env is None else env
    return {k: v for k, v in sorted(src.items())
            if k.startswith("FLASHNEXT_") and not any(s in k.upper() for s in _ENV_REDACT)}


def env_meta() -> dict:
    keys = ("NEURON_RT_VISIBLE_CORES", "NEURON_RT_DISABLE_EXECUTION_BARRIER", "NEURON_RT_IO_RING_CACHE_SIZE",
            "NEURON_LIBTORCH_CACHE_ROOT", "NEURON_LIBTORCH_PARALLEL_COMPILE_WORKERS")
    d = {k: os.environ.get(k) for k in keys}
    d.update({k: v for k, v in sorted(os.environ.items()) if k.startswith("VIBESYS_") and "TOKEN" not in k})
    d.update(flashnext_env())
    d["loadavg"] = os.getloadavg()
    d["time"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return d


def write_row(path: Path, row: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")
    print("ROW " + json.dumps({k: row.get(k) for k in ("kind", "impl", "device_ms")} | {"args": row.get("args")},
                              default=str), flush=True)


# ------------------------------------------------------------------------------------------- heartbeat watchdog
class Beat:
    """A rank's progress marker: one line (time, message) rewritten in its own file; the parent's watchdog reads the
    newest file mtime across ranks."""

    def __init__(self, hb_dir, rank: int):
        self.path = Path(hb_dir) / f"r{rank}"

    def __call__(self, msg: str) -> None:
        self.path.write_text(f"{time.time():.0f} {msg}\n")
        print(f"[beat r{self.path.name[1:]}] {msg}", flush=True)


def _rank_entry(target, rank, cores, port, args):
    """Like engine.launch._worker (NRT env per rank, gloo world), with a 4-hour gloo timeout."""
    from datetime import timedelta

    world = len(cores)
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = str(world)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "900")
    import torch
    import torch.distributed as dist

    torch.set_num_threads(int(os.environ.get("FLASHNEXT_RANK_THREADS", "2")))
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=timedelta(hours=4))
    try:
        target(rank, world, args)
    finally:
        try:
            dist.destroy_process_group()
        except Exception:  # noqa: BLE001
            pass


def spawn_watched(target, cores: list[int], args, hb_dir: Path, stall_s: float, label: str,
                  deadline_s: float | None = None) -> int:
    """Run target(rank, world, args) on one process per core. Kill the group when no rank has beaten for stall_s
    seconds (print every rank's last beat: where it stalled), when a rank dies, or deadline_s after the spawn (so the
    caller can still summarize inside its job's timeout). Returns 0, the failing exit code, 124 on a stall or 125 at
    the deadline."""
    hb_dir.mkdir(parents=True, exist_ok=True)
    port = free_port()
    os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{free_port()}"
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_rank_entry, args=(target, r, cores, port, args)) for r in range(len(cores))]
    t0 = time.time()
    (hb_dir / "spawned").write_text(f"{t0:.0f} {label}\n")
    for p in procs:
        p.start()
    rc = 0
    try:
        while any(p.exitcode is None for p in procs):
            time.sleep(5)
            dead = [p for p in procs if p.exitcode not in (None, 0)]
            if dead:
                rc = dead[0].exitcode or 1
                print(f"[watchdog {label}] rank exited with {rc}; stopping the group", flush=True)
                break
            beats = [f for f in hb_dir.iterdir() if f.is_file()]
            if deadline_s is not None and time.time() - t0 > deadline_s:
                rc = 125
                print(f"[watchdog {label}] DEADLINE: {deadline_s:.0f} s after the spawn. Last beat per rank:", flush=True)
                for f in sorted(beats):
                    print(f"  {f.name}: {f.read_text().strip()}", flush=True)
                break
            newest = max(f.stat().st_mtime for f in beats)
            if time.time() - newest > stall_s:
                rc = 124
                print(f"[watchdog {label}] STALL: no progress for {time.time() - newest:.0f} s (bound {stall_s:.0f} s)."
                      f" Last beat per rank:", flush=True)
                for f in sorted(beats):
                    print(f"  {f.name}: {f.read_text().strip()}", flush=True)
                break
    finally:
        for p in procs:
            if p.exitcode is None:
                p.terminate()
        for p in procs:
            p.join(timeout=30)
            if p.exitcode is None:
                p.kill()
                p.join()
    print(f"[watchdog {label}] group done rc={rc} after {time.time() - t0:.0f} s", flush=True)
    return rc


def main_guard(fn) -> None:
    try:
        rc = fn()
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        rc = 1
    sys.exit(rc or 0)
