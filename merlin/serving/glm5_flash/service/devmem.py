"""gpu-mtp plan 4 stage 3d: this rank's device memory from the Neuron caching allocator's own counters
(`libtorch_neuronx_lite._compiler._C._get_memory_stats`): tensor bytes allocated now / at peak, and the segments the
allocator holds from the runtime (reserved) now / at peak, plus its OOM / drain-retry counts. These count tensors only:
the NEFFs' shared scratchpad (~1.8 GiB with the 8192-row prefill graphs), code and the runtime's rings come on top
(j16's OOM dump: 23.93 GiB of a 24 GiB LNC2 HBM in use when an 8 MiB tensor was refused). The driver's sysfs counters
are not used: under this runtime (NEURON_RT_MAP_HBM) they did not show the ranks' tensors (j17); these allocator
counters read 0 in the j18 service too, so they are a diagnostic of the probe only (the reliable headroom number is
the probe's allocate-until-refused free HBM)."""

from __future__ import annotations

GIB = float(1 << 30)


def alloc_stats(index: int = 0) -> dict | None:
    """{allocated, allocated_peak, reserved, reserved_peak (bytes), ooms, drain_retry_fail} of device `index` (each rank
    sees one core: 0); None without the Neuron allocator (CPU tests, the stub)."""
    try:
        from libtorch_neuronx_lite._compiler import _C

        s = _C._get_memory_stats(index)
        return dict(allocated=s["allocated_bytes"]["current"], allocated_peak=s["allocated_bytes"]["peak"],
                    reserved=s["reserved_bytes"]["current"], reserved_peak=s["reserved_bytes"]["peak"],
                    ooms=s.get("num_ooms", 0), drain_retry_fail=s.get("num_alloc_drain_retry_fail", 0))
    except Exception:  # noqa: BLE001
        return None


def summary(m: dict | None) -> str:
    """One log line in GiB."""
    if not m:
        return "device mem n/a"
    g = lambda k: m.get(k, 0) / GIB  # noqa: E731
    return (f"device tensors {g('allocated'):.3f} GiB (peak {g('allocated_peak'):.3f}), reserved {g('reserved'):.3f} "
            f"GiB (peak {g('reserved_peak'):.3f}), ooms {m.get('ooms')}")


def gib(m: dict | None, key: str = "reserved") -> float | None:
    return None if not m else round(m.get(key, 0) / GIB, 3)
