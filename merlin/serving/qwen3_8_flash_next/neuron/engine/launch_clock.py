"""Plan 131: the launch thread's observed-completion clock (program.run_region_list, pd_export).

A core runs its executions in order (NRT's compute queue 0 gives every execution a strictly ordered sequence number),
so a wait on one launch's outputs that returned shows every earlier launch complete too. The clock turns that into an
explicit rule for readers that bypass the backend (plan 131's libnrt export reads, removed): a launch is stamped right
after its launch call returns (stamps grow in launch order: one launch thread per process, one process per core) and
the stamp of every launch a wait returned on is observed; an item may be read natively only when its stamp is <=
`done`, the largest observed stamp: completion is OBSERVED, never inferred from issue order or timing.

Tests swap `CLOCK` for a fresh LaunchClock (every user reads `launch_clock.CLOCK` at call time)."""

from __future__ import annotations

import threading

FOREIGN = 1 << 62  # the stamp of a launch made on another thread than the clock's: never complete by the clock


class LaunchClock:
    """Plan 131: the launch thread's observed-completion clock (one per process: a process drives one core).

    `stamp()` numbers a device launch right after its launch call returns (stamps increase in launch order: one
    launch thread), `observe(s)` records that the launch thread SAW the launch stamped s complete (a wait on its
    outputs returned). A core runs its executions in order (NRT's compute queue 0: strictly ordered sequence numbers),
    so every launch stamped <= `done` has completed. Plan 131's native export reads (since removed) started only on
    items stamped <= done: completion is observed, never inferred from issue order or timing. Stamped launches: every
    region of run_region_list, every export gather (pd_export.export_more, export_begin's state and open-key takes);
    observations: run_region_list's waits."""

    __slots__ = ("n", "done", "observed", "owner", "foreign")

    def __init__(self):
        self.n = 0  # stamps issued (the latest launch's stamp)
        self.done = 0  # the largest stamp whose completion a wait observed (0: none)
        self.observed = 0  # observations
        self.owner = None  # the launch thread (bound at the first stamp, or bind())
        self.foreign = 0  # stamps asked for on another thread (FOREIGN: their order against ours is unknown)

    def bind(self) -> None:
        """This thread is the launch thread from now on."""
        self.owner = threading.get_ident()

    def stamp(self) -> int:
        me = threading.get_ident()
        if self.owner is None:
            self.owner = me
        elif me != self.owner:
            self.foreign += 1
            return FOREIGN
        self.n += 1
        return self.n

    def observe(self, s: int) -> None:
        """The launch stamped s completed (its wait returned on the launch thread; a FOREIGN stamp or another thread's
        wait proves nothing here)."""
        if s >= FOREIGN or threading.get_ident() != self.owner:
            return
        if s > self.done:
            self.done = s
        self.observed += 1

    def complete(self, s: int) -> bool:
        """The launch stamped s is known complete (a wait on it, or on a later launch, returned)."""
        return s <= self.done


CLOCK = LaunchClock()
