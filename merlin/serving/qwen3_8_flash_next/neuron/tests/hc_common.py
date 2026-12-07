"""Shared helpers for the hyperconnection / ple / head device tests: compiled-fn cache and result log."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

# one compiled function serves many static shapes (and ranks); dynamo's default limit is 8
torch._dynamo.config.recompile_limit = 512
torch._dynamo.config.accumulated_recompile_limit = 4096

ROOT = Path(__file__).resolve().parents[5]
_FN: dict = {}


def compiled(fn):
    """One compiled region per Python function (dynamo recompiles per static shape)."""
    c = _FN.get(fn)
    if c is None:
        c = _FN[fn] = rt.compile(fn)
    return c


def run(fn, *args, **kwargs):
    """Compile + run on device, return outputs on CPU (tensors / tuples)."""
    out = compiled(fn)(*args, **kwargs)
    rt.wait(out)
    return _cpu(out)


def _cpu(o):
    if isinstance(o, torch.Tensor):
        return o.cpu()
    if isinstance(o, (tuple, list)):
        return type(o)(_cpu(x) for x in o)
    return o


def record(family: str, **row):
    p = ROOT / "logs" / family / "test_results.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    row["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(p, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
