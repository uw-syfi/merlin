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

import contextlib
import inspect
import os
import statistics
import sys
import threading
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


_PRECOMPILE_PROBES = None  # lazily resolved tuple of zero-arg callables (never the boolean result)


def _resolve_precompile_probes() -> tuple:
    try:
        from libtorch_neuronx_lite.compile import native_backend as nb
    except ImportError:
        return ()
    probes = []
    for attr in ("is_native_precompile", "_is_native_precompile", "is_precompiling", "is_precompile_enabled"):
        fn = getattr(nb, attr, None)
        if callable(fn):
            probes.append(fn)
    for attr in ("_PRECOMPILE", "_PRECOMPILE_MODE", "_IN_PRECOMPILE", "_native_precompile", "PRECOMPILE"):
        if not hasattr(nb, attr):
            continue
        val = getattr(nb, attr, None)
        getter = getattr(val, "get", None)
        if callable(getter):
            probes.append(getter)
        elif isinstance(val, bool):
            probes.append(lambda _nb=nb, _a=attr: getattr(_nb, _a, None) is True)
    return tuple(probes)


def _is_native_precompile() -> bool:
    """True while `libtorch_neuronx_lite.compile.native_backend.native_precompile()` is active."""
    global _PRECOMPILE_PROBES
    probes = _PRECOMPILE_PROBES
    if probes is None:
        probes = _PRECOMPILE_PROBES = _resolve_precompile_probes()
    for probe in probes:
        try:
            if probe():
                return True
        except Exception:
            pass
    return False


# The decode chain's 2-slot output banks (out_reuse_scope; Engine._chain_launch): the native backend's execution
# outputs go to the bank's buffers of the step's parity instead of fresh allocations (no per-step `kbl_exec_pre`
# `IO_RING_CACHE` misses)
_NB_MOD = "libtorch_neuronx_lite.compile.native_backend"
_OUT_REUSE_TL = threading.local()
_OUT_REUSE_LOCK = threading.Lock()
_OUT_REUSE_NB = None
_OUT_REUSE_WRAPPER = None
_INELIGIBLE = object()
_OUT_REUSE_STATS: dict = {
    "hits": 0, "allocs": 0, "bypass_precompile": 0, "bypass_exec_ctx": 0,
    "bypass_meta": 0, "bypass_no_exec": 0, "bypass_ineligible": 0, "bypass_no_dev": 0,
    "ineligible_reasons": {},
}


def out_reuse_stats() -> dict:
    """Snapshot of the process-wide output-bank wrapper counters."""
    out = dict(_OUT_REUSE_STATS)
    out["ineligible_reasons"] = dict(_OUT_REUSE_STATS["ineligible_reasons"])
    return out


def out_reuse_active() -> bool:
    return getattr(_OUT_REUSE_TL, "ctx", None) is not None


def _suspend_out_reuse():
    prev = getattr(_OUT_REUSE_TL, "ctx", None)
    _OUT_REUSE_TL.ctx = None
    return prev


def _restore_out_reuse(prev) -> None:
    _OUT_REUSE_TL.ctx = prev


class _OutReuseCtx:
    __slots__ = ("slot_bank", "slot", "call_idx")

    def __init__(self, slot_bank: dict, slot: int):
        self.slot_bank = slot_bank
        self.slot = slot
        self.call_idx = 0


def _mark_ineligible(reason: str):
    reasons = _OUT_REUSE_STATS["ineligible_reasons"]
    reasons[reason] = reasons.get(reason, 0) + 1
    return _INELIGIBLE


def _inspect_out_reuse_artifact(artifact, nb, n_in: int):
    io_spec = getattr(artifact, "io_spec", None)
    out_specs = getattr(io_spec, "outputs", None) if io_spec is not None else None
    if out_specs is None:
        return _mark_ineligible("no_io_spec")
    pms = getattr(artifact, "pass_mutations", None)
    if pms is None:
        pms = getattr(io_spec, "pass_mutations", None)
    if pms is None:
        pms = ()
    elif not isinstance(pms, (list, tuple)):
        return _mark_ineligible("no_pass_mutations")
    in_specs = getattr(io_spec, "inputs", None)
    if in_specs is not None and len(in_specs) != n_in:
        return _mark_ineligible("input_count_mismatch")
    for pm in pms:
        if getattr(pm, "input_mutations", None):
            return _mark_ineligible("input_mutations")
        for om in getattr(pm, "output_mutations", None) or ():
            kind = getattr(om, "kind", None)
            kv = getattr(kind, "value", kind)
            if kv not in ("add", "alias"):
                return _mark_ineligible(f"output_mutation:{kv}")
    n_out = len(out_specs)
    al_map: dict[int, int] = {}
    for entry in getattr(io_spec, "aliases", None) or ():
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            oi, ii = entry
        elif hasattr(entry, "output_index") and hasattr(entry, "input_index"):
            oi, ii = entry.output_index, entry.input_index
        else:
            return _mark_ineligible("bad_alias")
        if (not isinstance(oi, int) or isinstance(oi, bool)
                or not isinstance(ii, int) or isinstance(ii, bool)
                or not (0 <= oi < n_out) or not (0 <= ii < n_in) or oi in al_map):
            return _mark_ineligible("bad_alias")
        al_map[oi] = ii
    specs = []
    for i, sp in enumerate(out_specs):
        shp_raw = getattr(sp, "shape", None)
        dt = getattr(sp, "dtype", None)
        if shp_raw is None or not isinstance(dt, torch.dtype):
            return _mark_ineligible("bad_output_spec")
        shp = tuple(shp_raw)
        if not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shp):
            return _mark_ineligible("bad_output_spec")
        specs.append((shp, dt, al_map.get(i)))
    specs_t = tuple(specs)
    ret_idx = tuple(i for i in range(n_out) if i not in al_map)
    if al_map and not pms:
        return _mark_ineligible("alias_without_pass_mutations")
    if pms:
        apply_fn = getattr(nb, "apply_output_mutations", None)
        if not callable(apply_fn):
            try:
                from libtorch_neuronx_lite._compiler.neuron_dynamo_backend.fx.io_mutation import (
                    apply_output_mutations as apply_fn,
                )
            except ImportError:
                apply_fn = None
        if not callable(apply_fn):
            return _mark_ineligible("no_apply_output_mutations")
        probe = [torch.empty(shp, dtype=dt, device="meta") for shp, dt, _ in specs_t]
        try:
            params = list(inspect.signature(apply_fn).parameters)
        except (TypeError, ValueError):
            params = []
        pms_first = bool(params and params[0] in ("pass_mutations", "mutations", "pms"))
        try:
            if len(params) >= 4 and not pms_first:
                res = apply_fn(list(probe), pms, "meta", None)
            elif len(params) == 3 and not pms_first:
                res = apply_fn(list(probe), pms, "meta")
            else:
                res = apply_fn(pms, list(probe)) if pms_first else apply_fn(list(probe), pms)
        except Exception:  # noqa: BLE001 - fall back to orig_lite on any SDK mismatch
            return _mark_ineligible("apply_output_mutations_error")
        if (not isinstance(res, (list, tuple)) or len(res) != len(ret_idx)
                or not all(a is probe[i] for a, i in zip(res, ret_idx))):
            return _mark_ineligible("apply_output_mutations_mismatch")
    return specs_t, ret_idx


def _make_out_reuse_wrapper(nb, orig_lite):
    meta_cache: dict = {}

    def _lite_execute_out_reuse(artifact, inputs):
        ctx = getattr(_OUT_REUSE_TL, "ctx", None)
        if ctx is None:
            return orig_lite(artifact, inputs)
        is_pre = getattr(nb, "_is_native_precompile", None)
        if is_pre() if is_pre is not None else _is_native_precompile():
            _OUT_REUSE_STATS["bypass_precompile"] += 1
            return orig_lite(artifact, inputs)
        get_ctx = getattr(nb, "get_execute_context", None)
        if get_ctx is None or get_ctx() is not None:
            _OUT_REUSE_STATS["bypass_exec_ctx"] += 1
            return orig_lite(artifact, inputs)
        ck = getattr(artifact, "cache_key", None)
        if ck is None:
            _OUT_REUSE_STATS["bypass_meta"] += 1
            return orig_lite(artifact, inputs)
        ci = ctx.call_idx
        ctx.call_idx = ci + 1
        exec_for = getattr(nb, "_executor_for", None)
        ex = None
        exec_map = getattr(nb, "_EXECUTORS", None)
        if isinstance(exec_map, dict):
            try:
                ex = exec_map.get(ck)
            except TypeError:
                _OUT_REUSE_STATS["bypass_meta"] += 1
                return orig_lite(artifact, inputs)
        if ex is None and callable(exec_for):
            ex = exec_for(artifact)
        if ex is None:
            ex = getattr(artifact, "executor", None)
        if ex is None:
            ex = getattr(artifact, "_executor", None)
        if ex is None or not callable(getattr(ex, "execute", None)):
            _OUT_REUSE_STATS["bypass_no_exec"] += 1
            return orig_lite(artifact, inputs)
        inp = inputs if type(inputs) is list else list(inputs)
        try:
            meta = meta_cache.get(ck)
        except TypeError:
            _OUT_REUSE_STATS["bypass_meta"] += 1
            return orig_lite(artifact, inputs)
        if meta is None:
            meta = _inspect_out_reuse_artifact(artifact, nb, len(inp))
            meta_cache[ck] = meta
        if meta is _INELIGIBLE:
            _OUT_REUSE_STATS["bypass_ineligible"] += 1
            return orig_lite(artifact, inputs)
        specs, ret_idx = meta
        slot_bank = ctx.slot_bank
        rkey = (ci, ctx.slot, ck)
        bufs = slot_bank.get(rkey)
        if bufs is None:
            dev = next((t.device for t in inp if isinstance(t, torch.Tensor)), None)
            if dev is None:
                dev = getattr(artifact, "device", None)
            if dev is None:
                _OUT_REUSE_STATS["bypass_no_dev"] += 1
                return orig_lite(artifact, inputs)
            bufs = [None if al_in is not None else torch.empty(shp, dtype=dt, device=dev)
                    for shp, dt, al_in in specs]
            slot_bank[rkey] = bufs
            _OUT_REUSE_STATS["allocs"] += 1
        outs = [buf if al_in is None else inp[al_in] for buf, (_, _, al_in) in zip(bufs, specs)]
        ex.execute(inp, outs)
        _OUT_REUSE_STATS["hits"] += 1
        return tuple(outs[i] for i in ret_idx)

    _lite_execute_out_reuse.__qfn_out_reuse__ = True
    return _lite_execute_out_reuse


def _install_out_reuse_hook() -> bool:
    """Lazily, idempotently wrap `libtorch_neuronx_lite.compile.native_backend._lite_execute`. No-op on CPU hosts."""
    global _OUT_REUSE_NB, _OUT_REUSE_WRAPPER
    nb = sys.modules.get(_NB_MOD)
    if nb is not None and nb is _OUT_REUSE_NB and getattr(nb, "_lite_execute", None) is _OUT_REUSE_WRAPPER:
        return True
    with _OUT_REUSE_LOCK:
        nb = sys.modules.get(_NB_MOD)
        if nb is None:
            try:
                from libtorch_neuronx_lite.compile import native_backend as nb
            except ImportError:
                return False
        if nb is _OUT_REUSE_NB and getattr(nb, "_lite_execute", None) is _OUT_REUSE_WRAPPER:
            return True
        orig = getattr(nb, "_lite_execute", None)
        if not callable(orig):
            return False
        if getattr(orig, "__qfn_out_reuse__", False):
            _OUT_REUSE_NB = nb
            _OUT_REUSE_WRAPPER = orig
            return True
        wrapper = _make_out_reuse_wrapper(nb, orig)
        nb._lite_execute = wrapper
        _OUT_REUSE_NB = nb
        _OUT_REUSE_WRAPPER = wrapper
        return True


@contextlib.contextmanager
def out_reuse_scope(bank_dict: dict, tag, slot: int):
    """Enable thread-local 2-slot output buffer reuse backed by `bank_dict[tag]` for the enclosed chain launch."""
    _install_out_reuse_hook()
    slot_bank = bank_dict.get(tag)
    if slot_bank is None:
        slot_bank = bank_dict[tag] = {}
    prev = getattr(_OUT_REUSE_TL, "ctx", None)
    _OUT_REUSE_TL.ctx = _OutReuseCtx(slot_bank, int(slot))
    try:
        yield
    finally:
        _OUT_REUSE_TL.ctx = prev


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
