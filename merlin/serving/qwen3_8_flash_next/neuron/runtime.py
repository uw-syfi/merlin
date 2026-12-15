"""Shared Neuron runtime helpers for the Flash-Next engine and its profiler.

Every op module, test and profiling unit uses these, so the engine and the profiler compile and time
code the same way (see notes.md, "TorchNeuron in the image").

- `BACKEND`: the native (lite) torch.compile backend, the one vllm-neuron 0.29 uses.
- `compile(fn)`: one compiled region (fullgraph). A region is one NEFF launch.
- `wait(out)`: completes the execution that produced `out` (torch.neuron.synchronize() does not cover the lite
  executor queue; reading back one element does, and executions retire in order).
- `bench(fn, *args)`: median synced latency and pipelined per-call time (wall clock).
"""

from __future__ import annotations

import os
import statistics
import time
from dataclasses import asdict, dataclass

import torch

import libtorch_neuronx_lite  # noqa: F401  names the PrivateUse1 "neuron" device

# Static-shape engine: one compiled graph per bucket, so a function legitimately compiles once per shape.
torch._dynamo.config.cache_size_limit = 4096
torch._dynamo.config.recompile_limit = 4096
torch._dynamo.config.accumulated_recompile_limit = 1 << 20

_BACKEND = None


def backend() -> str:
    global _BACKEND
    if _BACKEND is None:
        from libtorch_neuronx_lite.compile.native_backend import register

        from .nki_cache_key import install

        install()  # NKI cache keys cover each kernel's helper modules, before any kernel compiles
        _BACKEND = register()
    return _BACKEND


def device(index: int = 0) -> torch.device:
    return torch.device(f"neuron:{index}")


DIRECT_AOT_ENV = "FLASHNEXT_DIRECT_AOT"


def direct_aot_enabled(env=None) -> bool:
    """FLASHNEXT_DIRECT_AOT: off ("0") by default for A/B verification; set "1" to dispatch compiled regions
    directly to the captured AOTAutograd callable without PyTorch Dynamo guard overhead."""
    return (os.environ if env is None else env).get(DIRECT_AOT_ENV, "0").strip().lower() in (
        "1", "true", "yes", "on",
    )


def _is_native_precompile() -> bool:
    """True while `libtorch_neuronx_lite.compile.native_backend.native_precompile()` is active."""
    try:
        from libtorch_neuronx_lite.compile import native_backend as nb
    except ImportError:
        return False
    for attr in ("is_native_precompile", "is_precompiling", "is_precompile_enabled"):
        fn = getattr(nb, attr, None)
        if callable(fn):
            try:
                if fn():
                    return True
            except Exception:
                pass
    for attr in ("_PRECOMPILE", "_PRECOMPILE_MODE", "_IN_PRECOMPILE", "_native_precompile", "PRECOMPILE"):
        val = getattr(nb, attr, None)
        if val is True:
            return True
        if hasattr(val, "get"):
            try:
                if val.get():
                    return True
            except Exception:
                pass
    return False


def compile(fn, **kwargs):  # noqa: A001 - mirrors torch.compile
    return torch.compile(fn, backend=backend(), fullgraph=True, dynamic=False, **kwargs)


def compile_direct_aot(fn, *, static_arg_indices=None, **kwargs):
    """Compile `fn` with the native Neuron backend wrapped in `DirectAOT` (captures the AOTAutograd callable on first
    Dynamo trace and dispatches directly on steady-state hits; bypasses cleanly under `native_precompile()`)."""
    from .engine.program import DirectAOT

    orig_backend = torch._dynamo.lookup_backend(backend())
    return DirectAOT(
        fn, orig_backend, compile_kwargs=kwargs, bypass_check=_is_native_precompile,
        static_arg_indices=static_arg_indices,
    )


def _first(out):
    while isinstance(out, (tuple, list)):
        out = out[0]
    if isinstance(out, dict):
        out = next(iter(out.values()))
    return out


def wait(out) -> None:
    t = _first(out)
    if isinstance(t, torch.Tensor) and t.device.type == "neuron":
        t.reshape(-1)[:1].cpu()


@dataclass
class Timing:
    latency_ms: float  # median of individually synced calls
    pipelined_ms: float  # per call, back-to-back with bounded in-flight depth
    p90_latency_ms: float
    iters: int


def bench(fn, *args, iters: int = 50, warm: int = 5, inflight: int = 4, **kwargs) -> Timing:
    out = None
    for _ in range(warm):
        out = fn(*args, **kwargs)
    wait(out)
    lat = []
    for _ in range(iters):
        t = time.perf_counter()
        wait(fn(*args, **kwargs))
        lat.append((time.perf_counter() - t) * 1e3)
    t = time.perf_counter()
    for i in range(iters):
        out = fn(*args, **kwargs)
        if i % inflight == inflight - 1:
            wait(out)
    wait(out)
    pipe = (time.perf_counter() - t) * 1e3 / iters
    lat.sort()
    return Timing(statistics.median(lat), pipe, lat[int(0.9 * (len(lat) - 1))], iters)


EXPLORER = "/opt/aws/neuron/bin/neuron-explorer"


def _union_ns(spans):
    spans = sorted(spans)
    total, cur_s, cur_e = 0, None, None
    for s, e in spans:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def device_executions(trace_json) -> list[tuple[float, float, str | None]]:
    """[(start_ns, device_ms, model_name)] per execution in launch (start) order, from a neuron-explorer
    system-trace export. One execution = the union of its `nc_exec_running` spans over the physical cores of the
    LNC2 logical core (method from ServingStudioSim PR #105, nki_bench.exec_times_ms)."""
    import json
    from collections import defaultdict
    from pathlib import Path

    events = json.loads(Path(trace_json).read_text())["trace_event"]
    by_exec = defaultdict(list)
    for e in events:
        if e["name"] == "nc_exec_running":
            by_exec[(e.get("model_name"), e["exec_id"])].append((e["timestamp"], e["timestamp"] + e["duration"]))
    out = [(min(s for s, _ in spans), _union_ns(spans) / 1e6, model) for (model, _), spans in by_exec.items()]
    return sorted(out)


def device_exec_ms(trace_json) -> dict:
    """Device time per execution grouped by NEFF: {model_name: [ms, ...]}. NOTE: model_name is None on this
    runtime, so every NEFF lands in one group; use device_executions (launch order) to attribute."""
    from collections import defaultdict

    out = defaultdict(list)
    for _, ms, model in device_executions(trace_json):
        out[model].append(ms)
    return dict(out)


def device_bench(fn, *args, iters: int = 30, warm: int = 5, prof_dir: str | None = None, **kwargs) -> dict:
    """Run `fn` under the NRT system profile and return per-NEFF device execution times (ms).

    Returns {"neffs": {"launch<j>": {"median_ms", "min_ms", "p90_ms", "n", "model"}}, "total_median_ms": median over
    calls of the summed device time of the call's k launches, "p90_ms", "prof_dir"}.
    """
    import statistics
    import subprocess
    import tempfile
    from pathlib import Path

    out = None
    for _ in range(warm):
        out = fn(*args, **kwargs)
    wait(out)
    root = Path(prof_dir or tempfile.mkdtemp(prefix="nprof_", dir=os.environ.get("TMPDIR", "/tmp")))
    root.mkdir(parents=True, exist_ok=True)
    runtime = torch.classes.neuron.Runtime()
    runtime.start_profiling(str(root), ["system_profile"], [0], None, None)
    try:
        for _ in range(iters):
            wait(fn(*args, **kwargs))
    finally:
        runtime.stop_profiling()
    sessions = sorted(p for p in root.glob("*/*") if p.is_dir())
    if len(sessions) != 1:
        raise RuntimeError(f"expected one profile session under {root}, found {len(sessions)}")
    export = root / "trace.json"
    subprocess.run(
        [EXPLORER, "view", "-d", str(sessions[0]), "--output-format", "json", "--ignore-device-profile",
         "--system-trace-filter-event-type", "nc_exec_running", "--output-file", str(export), "--disable-ui",
         "--force"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=600,
    )
    ex = device_executions(export)
    # model_name is None on this runtime, so attribute by launch order: every call launches the same k NEFFs in
    # the same order (warm-up is outside the profile), so execution j belongs to position j % k of call j // k.
    if not ex or len(ex) % iters:
        raise RuntimeError(f"{len(ex)} executions in the profile is not a multiple of iters={iters}")
    k = len(ex) // iters
    calls = [sum(ms for _, ms, _ in ex[c * k : (c + 1) * k]) for c in range(iters)]
    neffs = {}
    for j in range(k):
        ts = sorted(ex[c * k + j][1] for c in range(iters))
        neffs[f"launch{j}"] = dict(median_ms=statistics.median(ts), min_ms=ts[0], p90_ms=ts[int(0.9 * (len(ts) - 1))],
                                   n=len(ts), model=ex[j][2])
    calls.sort()
    return dict(neffs=neffs, total_median_ms=statistics.median(calls), p90_ms=calls[int(0.9 * (len(calls) - 1))],
                prof_dir=str(root))


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    """||a-b|| / ||b|| in fp32 on CPU."""
    a = a.detach().cpu().float()
    b = b.detach().cpu().float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def env_summary() -> dict:
    keys = ("NEURON_RT_VISIBLE_CORES", "NEURON_LOGICAL_NC_CONFIG", "NEURONXCC_VERSION")
    out = {k: os.environ.get(k) for k in keys}
    import importlib.metadata as md

    for pkg in ("vllm-neuron", "libtorch-neuronx-lite", "neuronx-cc", "nki", "torch"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    return out


def timing_dict(t: Timing) -> dict:
    return asdict(t)
