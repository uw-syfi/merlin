"""In-graph collectives across LNC2 logical cores: a standalone sweep and the Sim `neuron_cc` runner's core.

Method (as scripts/probe_collectives.py, which wrote logs/bench/collectives_ingraph.jsonl): one process per logical
core (NEURON_RT_VISIBLE_CORES=<core>, NEURON_RT_NUM_CORES=1), a gloo world group, and functional collectives traced
into ONE compiled region. Two regions chain k=1 and k=33 collectives; the per-collective cost is the slope of the
NRT device time, (t33 - t1) / 32, so the fixed launch and the cross-rank start skew cancel. Rank 0's core is timed.

Differences from the probe (its world-16/32 rows were noisy or negative and it hit FailOnRecompileLimitHit):

- a fresh compiled function per (op, size, k), with dynamo's recompile limits raised before the first compile;
- a CPU (gloo) barrier before every timed call, so every rank launches each execution together and the device
  time is not dominated by waiting for a late peer;
- every point is measured `repeats` times (default 3) inside one profile session; `per_cc_device_ms` is the
  median of the per-repeat slopes (each slope from per-NEFF medians over `iters` calls).

Message sizes are per-rank bytes of the collective's input `x` (bf16, shape [world, n/world]):
all_reduce / reduce_scatter / all_to_all: the per-rank full buffer; all_gather: the per-rank input shard.
The chained form adds one elementwise op per step (and, for reduce_scatter, the `repeat` back to full size).

Standalone sweep (host side; run in the image like scripts/nrun.sh does, on your own cores only):

    python -m flashnext.neuron.sim_l1.collectives --cores 32-39 --out logs/bench/collectives_ingraph_v2.jsonl

The Sim runner calls `run_group(cores, points)`.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

OPS = ("all_reduce", "all_gather", "reduce_scatter", "all_to_all")
COMM_BYTES = (16384, 262144, 1048576, 4194304, 16777216)
KS = (1, 33)
CORES_PER_CHIP = 4
MODULE = "merlin.serving.qwen3_8_flash_next.neuron.sim_l1.collectives"  # not __name__: that is "__main__" under -m


def parse_cores(text: str) -> list[int]:
    out: list[int] = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def fabric(cores) -> str:
    """Sim fabric label of a core group: ranks per chip -> neuron_c1 / neuron_c2 / neuron_c4."""
    per_chip: dict[int, int] = {}
    for c in cores:
        per_chip[c // CORES_PER_CHIP] = per_chip.get(c // CORES_PER_CHIP, 0) + 1
    counts = set(per_chip.values())
    if len(counts) != 1:
        raise ValueError(f"cores {cores} put an uneven number of ranks on each chip")
    return {1: "neuron_c1", 2: "neuron_c2", 4: "neuron_c4"}[counts.pop()]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --------------------------------------------------------------------------------------------------------- worker


def _exec_spans(trace_json) -> dict:
    """{model_name: [(start_ns, ms), ...] sorted by start}: one entry per execution (union over physical cores)."""
    from collections import defaultdict

    from merlin.serving.qwen3_8_flash_next.neuron.runtime import _union_ns

    events = json.loads(Path(trace_json).read_text())["trace_event"]
    by_exec = defaultdict(list)
    for e in events:
        if e["name"] == "nc_exec_running":
            by_exec[(e.get("model_name"), e["exec_id"])].append((e["timestamp"], e["timestamp"] + e["duration"]))
    out = defaultdict(list)
    for (model, _), spans in by_exec.items():
        out[model].append((min(s for s, _ in spans), _union_ns(spans) / 1e6))
    return {m: sorted(v) for m, v in out.items()}


def _export(session_root: Path) -> dict:
    from merlin.serving.qwen3_8_flash_next.neuron.runtime import EXPLORER

    sessions = sorted(p for p in session_root.glob("*/*") if p.is_dir())
    if len(sessions) != 1:
        raise RuntimeError(f"expected one profile session under {session_root}, found {len(sessions)}")
    export = session_root / "trace.json"
    subprocess.run(
        [EXPLORER, "view", "-d", str(sessions[0]), "--output-format", "json", "--ignore-device-profile",
         "--system-trace-filter-event-type", "nc_exec_running", "--output-file", str(export), "--disable-ui",
         "--force"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=600,
    )
    return _exec_spans(export)


def _worker(rank: int, world: int, cores: list[int], master_port: int, points: list[tuple[str, int]],
            repeats: int, iters: int, warm: int, out_path: str) -> None:
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    os.environ.pop("NEURON_VISIBLE_DEVICES", None)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = str(world)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    import shutil
    from datetime import timedelta

    import torch
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc

    torch._dynamo.config.cache_size_limit = 4096
    torch._dynamo.config.recompile_limit = 4096
    torch._dynamo.config.accumulated_recompile_limit = 1 << 20

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{master_port}", rank=rank, world_size=world,
                            timeout=timedelta(minutes=30))
    group = dist.group.WORLD

    def barrier():  # dist.barrier() trips on the PrivateUse1 hooks; a CPU all_reduce is a barrier on gloo
        dist.all_reduce(torch.zeros(1))

    def one(op, x):
        if op == "all_reduce":
            return fc.all_reduce(x, "sum", group)
        if op == "all_gather":
            return fc.all_gather_tensor(x, 0, group)[: x.shape[0]]
        if op == "reduce_scatter":
            return fc.reduce_scatter_tensor(x, "sum", 0, group).repeat(world, 1)
        if op == "all_to_all":
            return fc.all_to_all_single(x, None, None, group)
        raise ValueError(op)

    def make(op, k):
        def f(x):
            for _ in range(k):
                x = one(op, x) * 0.5
            return x

        return f

    dev = rt.device(0)
    fab = fabric(cores)
    chips = len({c // CORES_PER_CHIP for c in cores})
    for op, nbytes in points:
        n = max(world * 128, nbytes // 2)
        n -= n % (world * 128)
        row = dict(op=op, world=world, cores=cores, chips=chips, fabric=fab, bytes=n * 2, method="ingraph_v2",
                   ks=list(KS), repeats=repeats, iters=iters)
        prof = None
        try:
            x = torch.full((world, n // world), float(rank + 1), dtype=torch.bfloat16).to(dev)
            fns = {k: rt.compile(make(op, k)) for k in KS}  # fresh compiled functions per point
            for k in KS:
                rt.wait(fns[k](x))
                barrier()
            for k in KS:
                for _ in range(warm):
                    barrier()
                    rt.wait(fns[k](x))
            barrier()
            if rank == 0:
                prof = Path(tempfile.mkdtemp(prefix="ncc_", dir=os.environ.get("TMPDIR", "/tmp")))
                runtime = torch.classes.neuron.Runtime()
                runtime.start_profiling(str(prof), ["system_profile"], [0], None, None)
            try:
                for _ in range(repeats):
                    for k in KS:
                        for _ in range(iters):
                            barrier()
                            rt.wait(fns[k](x))
            finally:
                if rank == 0:
                    runtime.stop_profiling()
            if rank == 0:
                spans = _export(prof)
                # The filtered export carries no model name, so executions are split by order: every repeat
                # runs `iters` calls of k=1 then `iters` calls of k=33, one execution each.
                execs = sorted(e for v in spans.values() for e in v)
                if len(execs) != repeats * len(KS) * iters:
                    raise RuntimeError(f"expected {repeats * len(KS) * iters} executions, got "
                                       f"{ {m: len(v) for m, v in spans.items()} }")
                reps = []
                for r in range(repeats):
                    rp = {}
                    for i, k in enumerate(KS):
                        lo = (r * len(KS) + i) * iters
                        rp[str(k)] = statistics.median(ms for _, ms in execs[lo:lo + iters])
                    reps.append(rp)
                slopes = [(rp[str(KS[1])] - rp[str(KS[0])]) / (KS[1] - KS[0]) for rp in reps]
                row.update(per_cc_device_ms=statistics.median(slopes), per_cc_device_ms_reps=slopes, raw=reps)
        except Exception as e:  # noqa: BLE001 - recorded verbatim in the row
            row["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        finally:
            if prof is not None:
                shutil.rmtree(prof, ignore_errors=True)
        barrier()
        if rank == 0:
            print(json.dumps(row), flush=True)
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
    dist.destroy_process_group()


# --------------------------------------------------------------------------------------------------------- launcher


def run_group(cores: list[int], points: list[tuple[str, int]], *, repeats: int = 3, iters: int = 20, warm: int = 3,
              out_path: str | None = None, master_port: int | None = None, timeout_s: float | None = None,
              ) -> list[dict]:
    """Spawn one process per core, measure every (op, bytes) point, return rank 0's rows in order.

    Rows are also appended to `out_path` (default: a temporary file) as each point finishes."""
    world = len(cores)
    if world < 2:
        raise ValueError("a collective group needs at least two cores")
    fabric(cores)
    own = out_path is None
    if own:
        fd, out_path = tempfile.mkstemp(prefix="ncc_rows_", suffix=".jsonl", dir=os.environ.get("TMPDIR", "/tmp"))
        os.close(fd)
    start = Path(out_path).stat().st_size if Path(out_path).exists() else 0
    port = master_port or free_port()
    spec = json.dumps(dict(world=world, cores=cores, master_port=port, points=points, repeats=repeats, iters=iters,
                           warm=warm, out_path=out_path))
    env = {k: v for k, v in os.environ.items() if k != "NEURON_VISIBLE_DEVICES"}
    procs = [subprocess.Popen([sys.executable, "-m", MODULE, "--worker", str(r), "--spec", spec], env=env)
             for r in range(world)]
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    rc = 0
    try:
        for p in procs:
            left = None if deadline is None else max(1.0, deadline - time.monotonic())
            rc |= p.wait(timeout=left) or 0
    except subprocess.TimeoutExpired:
        rc = -1
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
    rows = []
    if Path(out_path).exists():
        with open(out_path) as f:
            f.seek(start)
            rows = [json.loads(line) for line in f if line.strip()]
    if own:
        os.unlink(out_path)
    done = {(r["op"], r["bytes"]) for r in rows}
    for op, nbytes in points:  # a point the group never reported (crash / timeout)
        n = max(world * 128, nbytes // 2)
        n -= n % (world * 128)
        if (op, n * 2) not in done:
            rows.append(dict(op=op, world=world, cores=cores, bytes=n * 2,
                             error=f"rank group exited with status {rc} before reporting this point"))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--spec", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--cores", help="logical cores of ONE group, e.g. 32-39 or 32,36,40,44")
    ap.add_argument("--ops", default=",".join(OPS))
    ap.add_argument("--sizes", default=",".join(map(str, COMM_BYTES)))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--port", type=int, default=None, help="gloo MASTER_PORT (default: a free port)")
    ap.add_argument("--timeout", type=float, default=None, help="kill the group after this many seconds")
    ap.add_argument("--out", default="logs/bench/collectives_ingraph_v2.jsonl")
    a = ap.parse_args()
    if a.worker is not None:
        s = json.loads(a.spec)
        _worker(a.worker, s["world"], s["cores"], s["master_port"], [tuple(p) for p in s["points"]], s["repeats"],
                s["iters"], s["warm"], s["out_path"])
        return
    cores = parse_cores(a.cores)
    points = [(op, int(b)) for op in a.ops.split(",") for b in a.sizes.split(",")]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows = run_group(cores, points, repeats=a.repeats, iters=a.iters, out_path=a.out, master_port=a.port,
                     timeout_s=a.timeout)
    bad = [r for r in rows if "error" in r]
    print(f"# {len(rows) - len(bad)} ok, {len(bad)} errors", flush=True)


if __name__ == "__main__":
    main()
