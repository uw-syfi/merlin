"""Shared bench helpers for bench_hc / bench_ple / bench_head: grids, JSONL rows, one-region timing."""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

# one compiled function serves many static shapes (and ranks); dynamo's default limit is 8
torch._dynamo.config.recompile_limit = 512
torch._dynamo.config.accumulated_recompile_limit = 4096

ROOT = Path(__file__).resolve().parents[5]
DECODE_BATCH = [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256]
PREFILL_TOKENS = [1, 7, 128, 256, 384, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192]
TP = [1, 2, 4, 8, 16]
_ENV = None
_FN: dict = {}


def compiled(fn):
    c = _FN.get(fn)
    if c is None:
        c = _FN[fn] = rt.compile(fn)
    return c


def cases(quick: bool = False):
    """(phase, tokens, batch): decode rows have tokens == batch (one token per sequence)."""
    dec = [1, 4, 32, 256] if quick else DECODE_BATCH
    pre = [128, 1024, 8192] if quick else PREFILL_TOKENS
    return [("decode", b, b) for b in dec] + [("prefill", t, 1) for t in pre]


class Emitter:
    def __init__(self, family: str, out: str | None = None):
        global _ENV
        if _ENV is None:
            _ENV = rt.env_summary()
        self.path = Path(out) if out else ROOT / "logs" / "bench" / f"{family}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.family = family

    def time(self, kind: str, impl: str, phase: str, tokens: int, batch: int, fn, *args, tp: int = 1,
             context: int = 0, iters: int = 30, extra: dict | None = None, **kwargs):
        """Compile fn (one region), time it with runtime.bench, append one row. Errors become rows too."""
        row = dict(kind=kind, impl=impl, phase=phase, tokens=tokens, batch=batch, context=context, tp=tp, ep=1,
                   dtype="bfloat16")
        try:
            f = compiled(fn)
            t0 = time.perf_counter()
            rt.wait(f(*args, **kwargs))
            row["first_call_s"] = round(time.perf_counter() - t0, 2)
            t = rt.bench(f, *args, iters=iters, **kwargs)
            row.update(latency_ms=t.latency_ms, pipelined_ms=t.pipelined_ms, p90_latency_ms=t.p90_latency_ms)
            d = rt.device_bench(f, *args, iters=iters, **kwargs)
            row.update(device_ms=d["total_median_ms"], device_neffs=len(d["neffs"]))
            import shutil
            shutil.rmtree(d["prof_dir"], ignore_errors=True)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            row.update(latency_ms=None, pipelined_ms=None, p90_latency_ms=None,
                       error=f"{type(e).__name__}: {str(e)[:800]}")
        if extra:
            row.update(extra)
        row["env"] = _ENV
        with open(self.path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k != "env"}), flush=True)
        return row

    def emit(self, **row):
        row.setdefault("env", _ENV)
        with open(self.path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k != "env"}), flush=True)


def parser(desc: str):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--quick", action="store_true", help="small grid")
    ap.add_argument("--out", default=None, help="JSONL path (default logs/bench/<family>.jsonl)")
    ap.add_argument("--only", default=None, help="comma list of kinds to run")
    return ap


def want(args, kind: str) -> bool:
    return args.only is None or kind in args.only.split(",")
