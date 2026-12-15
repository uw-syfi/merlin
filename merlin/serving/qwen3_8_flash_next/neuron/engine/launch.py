"""SPMD launcher: one process per logical core, gloo world group, in-graph collectives.

Run inside the image (scripts/nrun.sh) with a unique NEURON_RT_ROOT_COMM_ID per process group:
    scripts/nrun.sh -e NEURON_RT_ROOT_COMM_ID=127.0.0.1:63510 -- python -m flashnext.neuron.engine.<script> ...
"""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import time


# NEURON_RT_EXEC_TIMEOUT without the execution barrier (see _worker); the P/D router fails a silent pool only past it
# (service/pd_runtime.silent_kill_s), so a NEFF that hangs times out in its rank, which names it, first
EXEC_TIMEOUT_DEFAULT_S = 900


def barrier():
    """dist.barrier() trips on the PrivateUse1 hooks; a CPU all_reduce over gloo is a barrier."""
    import torch
    import torch.distributed as dist

    dist.all_reduce(torch.zeros(1))


def _worker(main, rank, cores, port, args):
    world = len(cores)
    # neuronx-cc writes its log into the working directory: a fresh temp dir per rank, never the repository
    # (neuron-safeguards item 3). Paths a rank reads or writes are absolute.
    os.chdir(tempfile.mkdtemp(prefix=f"qfn_r{rank}_"))
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = str(world)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ.setdefault("NEURON_LIBTORCH_COMPILATION_TIMEOUT", "7200")
    # NRT's per-execution barrier makes every collective-bearing launch block the host for ~1 ms (8 ranks) to
    # ~2.3 ms (32 ranks); without it dispatch is ~0.1-0.15 ms and results are identical (logs/engine/probe_groups*).
    # The SPMD engine launches the same NEFF sequence on every rank, so the in-graph collectives synchronize.
    if os.environ.get("FLASHNEXT_EXEC_BARRIER", "0") != "1":
        os.environ["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
        # Without the barrier, a rank that reaches a collective NEFF first waits inside it for the others; the
        # default 30 s execution timeout then kills runs whose ranks finish first-call tracing / compiling at
        # different times (seen at 32 ranks under host load). Wait up to 15 min instead.
        os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", str(EXEC_TIMEOUT_DEFAULT_S))
    import torch
    import torch.distributed as dist

    # 32 ranks x torch's default intra-op pool (all host cores) drove the load average to ~1500 while loading
    # weights; a few threads per rank are plenty for host-side work (subprocesses such as neuronx-cc unaffected).
    torch.set_num_threads(int(os.environ.get("FLASHNEXT_RANK_THREADS", "4")))
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    try:
        main(rank, world, args)
    finally:
        with contextlib.suppress(Exception):
            dist.destroy_process_group()


def spawn(main, cores: list[int], port: int, args) -> int:
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_worker, args=(main, r, cores, port, args)) for r in range(len(cores))]
    for p in procs:
        p.start()
    rc = 0
    while procs:
        for p in list(procs):
            p.join(timeout=1)
            if p.exitcode is not None:
                procs.remove(p)
                rc |= p.exitcode
                if p.exitcode != 0:  # one rank died: the others would hang in a collective
                    for q in procs:
                        q.terminate()
    return rc


def logger(rank: int):
    t0 = time.time()

    def log(*a):
        print(f"[{time.time() - t0:7.1f}s r{rank}]", *a, flush=True, file=sys.stdout)

    return log


@contextlib.contextmanager
def precompile_scope():
    """Queue compilations without executing (native_precompile: placeholders, NRT untouched), wait once."""
    from libtorch_neuronx_lite.compile.native_backend import native_precompile

    with native_precompile():
        yield
