"""Production rank target: one process per logical core, exactly one frozen `Engine` per process.

The supervisor spawns the profile's replicas x world of these (multiprocessing "spawn"). Each sets its replica's NRT
root communicator, then enters seed `launch._worker`, which applies the seed NRT/thread environment, puts rank r of
replica k on its core (the supervisor's placement: the given cores, replica k's run of world consecutive ones) and
initializes the replica's gloo world before calling `rank_main`.
"""

from __future__ import annotations

import os
import signal

from . import cpu_diag, flight, host_budget, lifecycle, numa_place, pd_arena, procutil
from .profiles import PROFILES
from .replica import RankSpec, rank_logger, set_phase, warm_and_serve


def prepare_rank_process(spec: RankSpec) -> None:
    """Common rank-process setup: NUMA placement first (before any big allocation: numa_place), die with the
    supervisor, default SIGTERM, replica env (the PLE ring descriptors of a prefill pool: pd_arena.export_rings),
    faulthandler on SIGUSR1 into the rank's stacks file (flight.register_stack_dump: the supervisor's stall dump)."""
    if getattr(spec, "placement", None) is not None:
        numa_place.place_rank(spec.placement)
    pd_arena.export_rings(getattr(spec, "ple_rings", None))
    procutil.set_parent_death_signal(signal.SIGKILL)
    if os.getppid() != spec.supervisor_pid:  # supervisor already gone before the death signal was armed
        os._exit(lifecycle.EXIT_SPAWN)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGINT})
    signal.signal(signal.SIGTERM, signal.SIG_DFL)  # the group SIGTERM ends a rank immediately
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # interactive Ctrl-C: the supervisor stops the ranks
    flight.register_stack_dump(spec.log_dir, spec.pool or f"replica{spec.replica}", spec.rank)
    cpu_diag.start(spec.log_dir, f"{spec.pool or f'replica{spec.replica}'}_r{spec.rank}")  # FLASHNEXT_CPU_DIAG=1 only
    set_phase(spec, lifecycle.PHASE_SPAWNED)
    os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{spec.comm_port}"
    host_budget.apply_malloc_env()  # FLASHNEXT_MALLOC_ARENA_MAX / _MMAP_THRESHOLD (the profile's policy; plan 67)


def rank_entry(spec: RankSpec) -> None:
    """multiprocessing target (spawn context)."""
    prepare_rank_process(spec)
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import _worker

    _worker(rank_main, spec.rank, list(spec.cores), spec.gloo_port, spec, root=spec.work_root)


def rank_main(rank: int, world: int, spec: RankSpec) -> None:
    """Called by seed `launch._worker` once the gloo world is up."""
    set_phase(spec, lifecycle.PHASE_CONSTRUCT)
    log = rank_logger(spec)
    try:
        from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
        from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
        from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier
        from merlin.serving.qwen3_8_flash_next.neuron.engine.state import BLOCK

        ecfg = EngineConfig(**PROFILES[spec.profile].engine_kwargs())
        eng = Engine(ecfg, rank, world, log=log)
        warm_and_serve(eng, ecfg, spec, block=BLOCK, barrier=barrier, log=log)
    except BaseException as e:
        phase = lifecycle.PHASE_NAMES.get(spec.phases[spec.index], "?")
        log(f"rank failed in phase {phase}: {type(e).__name__}: {e}")
        raise
