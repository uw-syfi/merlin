"""Rank phases and the service's documented exit codes (README.md, "Exit codes").

Every rank records its current phase in a shared array the supervisor can read even after the rank died, so an
unexpected rank death is reported with the code of the phase it died in.
"""

from __future__ import annotations

# Rank phases (shared-array values).
PHASE_NONE = 0       # process object created, target not entered yet
PHASE_SPAWNED = 1    # rank target entered; NRT/thread env and the gloo process group are being set up
PHASE_CONSTRUCT = 2  # process group up; constructing the Engine (weights, device pools)
PHASE_WARMUP = 3     # compiling/executing the warmup shape grid
PHASE_RESET = 4      # loading the slot-reset region and waiting in the startup barrier
PHASE_READY = 5      # passed the post-warmup barrier
PHASE_SERVING = 6    # inside the replicated serving loop

PHASE_NAMES = {PHASE_NONE: "none", PHASE_SPAWNED: "spawned", PHASE_CONSTRUCT: "construct",
               PHASE_WARMUP: "warmup", PHASE_RESET: "reset", PHASE_READY: "ready", PHASE_SERVING: "serving"}

# Process exit codes.
EXIT_OK = 0          # clean shutdown after SIGTERM/SIGINT
EXIT_CONFIG = 10     # invalid CLI/profile/log dir, or the engine's reported config differs from the profile
EXIT_SPAWN = 11      # a rank failed to start or died before/during process-group init (spawn/init)
EXIT_CONSTRUCT = 12  # a rank died while constructing the Engine
EXIT_WARMUP = 13     # a rank died (or a shape failed) during warmup, slot-reset load or the startup barrier
EXIT_SERVING = 14    # a rank died after readiness
EXIT_FRONTEND = 15   # the HTTP listener could not be bound or the frontend failed
EXIT_INTERNAL = 16   # unexpected supervisor error

EXIT_NAMES = {EXIT_OK: "ok", EXIT_CONFIG: "config", EXIT_SPAWN: "spawn/init", EXIT_CONSTRUCT: "construct",
              EXIT_WARMUP: "warmup", EXIT_SERVING: "serving", EXIT_FRONTEND: "frontend",
              EXIT_INTERNAL: "internal"}


def exit_code_for_phase(phase: int) -> int:
    """Exit code for an unexpected rank death in `phase`."""
    if phase <= PHASE_SPAWNED:
        return EXIT_SPAWN
    if phase == PHASE_CONSTRUCT:
        return EXIT_CONSTRUCT
    if phase in (PHASE_WARMUP, PHASE_RESET):
        return EXIT_WARMUP
    return EXIT_SERVING
