"""Host launch overhead for the Sim L1 profiler: region_launch_overhead(num_regions, dtype).

THIS KIND'S TIME IS WALL CLOCK, NOT DEVICE TIME. Every other sim_l1 kind reports NRT device time per region; the
gap between regions (host launch, executor queueing, inter-NEFF scheduling) is what this kind measures. One step =
`num_regions` back-to-back launches of DISTINCT trivial compiled regions (`x + c_i`, one NEFF each, chained so
each consumes the previous output), then a wait; `device_ms` is the pipelined wall time per step
(`runtime.bench(..., inflight=1)` as scripts/probe_overhead.py `chain_k_regions`: mean wall per step over `iters`
steps; the median of 3 such runs), so it includes the trivial regions' own (~10 us) device time.

Input: [1, 2560] bf16 (one decode token), the probe's tokens=1 case.
"""

from __future__ import annotations

import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

from . import Region, builder

H = 2560
_REGIONS: list = []  # compiled trivial regions, reused across specs (region i is the same NEFF in every chain)


def _make(i: int):
    c = float(i + 1) / 64.0

    def f(a):
        return a + c

    return f


def _regions(n: int):
    while len(_REGIONS) < n:
        _REGIONS.append(rt.compile(_make(len(_REGIONS))))
    return _REGIONS[:n]


@builder("region_launch_overhead")
def region_launch_overhead(impl, num_regions, dtype="bf16", iters: int = 50):
    if impl != "torch":
        raise ValueError(impl)
    if num_regions < 1:
        raise ValueError("num_regions must be >= 1")
    parts = _regions(num_regions)
    x = torch.randn(1, H, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16).to(rt.device(0))

    def step(a):
        for p in parts:
            a = p(a)
        return a

    rt.wait(step(x))  # compile + first run of every region
    runs = sorted((rt.bench(step, x, iters=iters, warm=5, inflight=1) for _ in range(3)), key=lambda t: t.pipelined_ms)
    t = runs[1]
    measured = dict(device_ms=t.pipelined_ms, wall_pipelined_ms=t.pipelined_ms, wall_latency_ms=t.latency_ms,
                    neffs=num_regions, time_kind="wall")
    return Region(step, (x,), measured=measured)
