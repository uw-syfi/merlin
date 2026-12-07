"""Shared AWS Trainium2 (libtorch-neuronx-lite) runtime helpers for Haru-4B."""

from __future__ import annotations

import os
import statistics
import time
from dataclasses import dataclass
from typing import Any

import torch

_BACKEND: str | None = None
_LITE_IMPORTED = False


def _ensure_lite() -> bool:
    global _LITE_IMPORTED
    if _LITE_IMPORTED:
        return True
    os.environ.setdefault("TORCH_NEURONX_DYNAMO_BACKEND_ONLY", "1")
    os.environ.setdefault("VLLM_NEURON_BACKEND", "neuron")
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", "127.0.0.1:63182")
    os.environ.setdefault("NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS", "63")
    try:
        import libtorch_neuronx_lite  # noqa: F401
    except ImportError:
        return False
    torch._dynamo.config.cache_size_limit = 4096
    torch._dynamo.config.recompile_limit = 4096
    torch._dynamo.config.accumulated_recompile_limit = 1 << 20
    _LITE_IMPORTED = True
    return True


def is_neuron_available() -> bool:
    return _ensure_lite() and hasattr(torch, "neuron") and bool(torch.neuron.is_available())


def backend() -> str:
    global _BACKEND
    if _BACKEND is None:
        if not _ensure_lite():
            raise RuntimeError("libtorch_neuronx_lite is not available in this environment")
        from libtorch_neuronx_lite.compile.native_backend import register

        _BACKEND = register()
    return _BACKEND


def device(index: int = 0) -> torch.device:
    _ensure_lite()
    return torch.device(f"neuron:{index}")


def compile_fn(fn, **kwargs):
    return torch.compile(fn, backend=backend(), fullgraph=True, dynamic=False, **kwargs)


def _first_tensor(out: Any) -> torch.Tensor | None:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)):
        for item in out:
            t = _first_tensor(item)
            if t is not None:
                return t
    if isinstance(out, dict):
        for item in out.values():
            t = _first_tensor(item)
            if t is not None:
                return t
    return None


def wait(out: Any) -> None:
    """Synchronize the Neuron lite executor queue by reading back one element."""
    t = _first_tensor(out)
    if t is not None and t.device.type == "neuron":
        t.reshape(-1)[:1].cpu()


def hbm_usage_bytes(core: int | None = None) -> dict[str, int]:
    """Driver-reported device HBM usage (bytes) on ``neuron0``.

    When ``core is None`` (default), aggregates across all 8 physical NeuronCores on the chip
    so logical-core-to-physical-core remapping is always captured accurately.
    """
    base = "/sys/class/neuron_device/neuron0/neuron_core{}/stats/memory_usage/device_mem"
    phys_cores = range(8) if core is None else (2 * (core % 4), 2 * (core % 4) + 1)
    out: dict[str, int] = {}
    for phys in phys_cores:
        root = base.format(phys)
        try:
            names = os.listdir(root)
        except OSError:
            continue
        for name in names:
            path = os.path.join(root, name, "total") if os.path.isdir(os.path.join(root, name)) else os.path.join(root, name)
            try:
                with open(path, encoding="utf-8") as fh:
                    out[name] = out.get(name, 0) + int(fh.read().split()[0])
            except (OSError, ValueError, IndexError):
                pass
    return out


def hbm_summary_gib(core: int | None = None) -> dict[str, float]:
    raw = hbm_usage_bytes(core)
    if not raw:
        return {}
    keys = (
        "present",
        "peak",
        "tensors",
        "model_code",
        "constants",
        "model_shared_scratchpad",
        "nonshared_scratchpad",
        "runtime_memory",
        "collectives",
        "dma_rings",
    )
    out = {k: round(raw[k] / (1024**3), 3) for k in keys if k in raw and raw[k] > 0}
    if "present" not in out and "total" in raw:
        out["present"] = round(raw["total"] / (1024**3), 3)
    return out


@dataclass
class StepTiming:
    p50_ms: float
    p90_ms: float
    mean_ms: float
    iters: int


def bench_fn(fn, *args, iters: int = 30, warm: int = 5, **kwargs) -> StepTiming:
    out = None
    for _ in range(warm):
        out = fn(*args, **kwargs)
    wait(out)
    lat: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        wait(fn(*args, **kwargs))
        lat.append((time.perf_counter() - t0) * 1e3)
    lat.sort()
    return StepTiming(
        p50_ms=statistics.median(lat),
        p90_ms=lat[int(0.9 * (len(lat) - 1))],
        mean_ms=sum(lat) / len(lat),
        iters=iters,
    )
