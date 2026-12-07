"""ServingStudio Sim L1 adapter: build one op region from the engine's op modules and time it on device.

The Sim profiler (ServingStudioSim `profiling/runners/neuron/flashnext_ops.py`) imports this package inside the
Neuron SDK image (mounted through SERVINGSTUDIO_NEURON_EXTRA_SOURCE_DIRS) and calls

    measure(kind, impl, **args) -> {"device_ms", "wall_pipelined_ms", "wall_latency_ms", "neffs"}

Each family module (`hc`, `gdn`, `qsa`, `moe`, `ple`, `head`, `launch`) registers builders with `@builder(kind)`:
a builder takes `(impl, **args)` (the Sim table's args, minus `backend`) and returns a `Region`: the function to
compile as ONE region, its device inputs, and optional flop/byte estimates. Inputs are built the way the family's
bench script (`flashnext/neuron/bench/bench_<family>.py`) builds them, so a live row matches a bench row.

Timing is the NRT system-trace device time (`runtime.device_bench`, median over `iters` calls), the same contract
as `logs/bench/*.jsonl` `device_ms`. Wall-clock fields are diagnostic only.
"""

from __future__ import annotations

import importlib
import shutil
from dataclasses import dataclass, field
from typing import Callable

FAMILIES = ("hc", "gdn", "qsa", "moe", "ple", "head", "launch")
_BUILDERS: dict[str, Callable] = {}
_COMPILED: dict = {}


@dataclass
class Region:
    fn: Callable
    args: tuple
    kwargs: dict = field(default_factory=dict)
    flops: float = 0.0
    bytes: float = 0.0
    # Some builders time several regions per call (e.g. a two-region mixer): device time is the sum of the
    # per-NEFF medians of the NEFFs that ran exactly `iters` times (runtime.device_bench).
    regions: int = 1
    # A builder may time the region itself (e.g. a wall-clock launch probe) and return the result here.
    measured: dict | None = None


def builder(kind: str):
    def deco(fn):
        if kind in _BUILDERS:
            raise ValueError(f"duplicate sim_l1 builder {kind}")
        _BUILDERS[kind] = fn
        return fn

    return deco


def _load(kind: str) -> Callable:
    if kind not in _BUILDERS:
        for fam in FAMILIES:
            try:
                importlib.import_module(f"{__name__}.{fam}")
            except ModuleNotFoundError as e:
                if e.name != f"{__name__}.{fam}":
                    raise
    if kind not in _BUILDERS:
        raise KeyError(f"no sim_l1 builder for kind {kind!r}")
    return _BUILDERS[kind]


def compiled(fn):
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    c = _COMPILED.get(fn)
    if c is None:
        c = _COMPILED[fn] = rt.compile(fn)
    return c


def measure(kind: str, impl: str, iters: int = 30, **args) -> dict:
    """Build `kind`/`impl` at `args`, compile it as one region, return device + wall timings (ms)."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    torch._dynamo.config.recompile_limit = 4096
    torch._dynamo.config.accumulated_recompile_limit = 1 << 20
    region = _load(kind)(impl, **args)
    if region.measured is not None:
        return dict(region.measured, flops=region.flops, bytes=region.bytes)
    f = compiled(region.fn)
    rt.wait(f(*region.args, **region.kwargs))
    wall = rt.bench(f, *region.args, iters=iters, **region.kwargs)
    dev = rt.device_bench(f, *region.args, iters=iters, **region.kwargs)
    shutil.rmtree(dev["prof_dir"], ignore_errors=True)
    if not dev["total_median_ms"] > 0:
        raise RuntimeError(f"{kind}/{impl}: device trace returned no execution time ({dev['neffs']})")
    return dict(
        device_ms=dev["total_median_ms"],
        wall_pipelined_ms=wall.pipelined_ms,
        wall_latency_ms=wall.latency_ms,
        neffs=len(dev["neffs"]),
        flops=region.flops,
        bytes=region.bytes,
    )


def kinds() -> list[str]:
    for fam in FAMILIES:
        try:
            importlib.import_module(f"{__name__}.{fam}")
        except ModuleNotFoundError:
            pass
    return sorted(_BUILDERS)
