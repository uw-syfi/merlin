"""glm-agentx-uc-c64 plan 2: rank 0's start-up host-memory line (`settings.host_memory_check`), after the device self-test
(weights loaded, the host prefix tier still empty), for a profile with host_reserve_gb. A node without the room raises: the
worker reports it and exits with its stage's code. The frontend checks again at ready
(host_memory.py). Installed at the end of selftest.py, whose line numbers are part of its regions' compile-cache keys."""

from __future__ import annotations


def install(g: dict) -> None:
    """Wrap the selftest module's `run_engine` (g: its globals; called once, at its end)."""
    if g.get("HOST_MEMORY_LINE"):
        return
    orig = g["run_engine"]

    def run_engine(eng, rank: int, world: int, log, progress=None, stub: bool = False, release=None) -> list[dict]:
        from merlin.serving.glm5_flash.service import host_memory
        from merlin.serving.glm5_flash.service import settings as S

        out = orig(eng, rank, world, log, progress, stub=stub, release=release)
        if rank == 0 and not stub:
            avail = S.mem_available_bytes()
            line = S.host_memory_check(S.profile(), avail, host_memory.node_available(avail))
            if line:
                log(line)
        return out

    run_engine.__doc__ = orig.__doc__
    g.update(run_engine=run_engine, HOST_MEMORY_LINE=True)
