"""Plan 57 export2's one device unknown: what `.cpu()` of a ~1 MB Neuron tensor (an async export's gather output)
costs the host thread, alone and while the core runs a ~60 ms region.

One LNC2 core (neuron:0), wall clock only (no NRT profiling). The export's shapes: a 64-block chunk gathered from 13
QSA layers' pools (k / v [64, 32, 1, 256] bf16 = 1 MiB each, comp [64, 8, 128] bf16 = 128 KiB: 39 outputs, 27.6 MiB)
by one compiled take (fresh device outputs, as pd_export's `take`), and a busy region (a chain of 8192^3 bf16
matmuls, launched back to back until >= --busy-ms are in flight).

Cases (each `reps` fresh gathers; per .cpu(): wall ms and the thread's CPU ms, so "blocked waiting for the DMA" and
"busy copying on the host" read apart; the *_gil cases repeat idle / busy_after with a GIL-probe thread spinning, whose
count advances only if .cpu() releases the GIL: kept apart, its 5 ms switch interval would skew the walls):
- idle: gather, wait, then .cpu() each output; also `dst.copy_(t)` into a resident host buffer (export2's arena
  write without the intermediate tensor) and one whole-chunk tensor;
- busy_after: gather, wait, launch the busy regions, then .cpu() each output while they run (the gathers are done:
  does the readback overlap the compute, or queue behind it?);
- busy_engine_order: gather and busy regions launched back to back (the prefill step's order: boundary gathers, then
  the step's regions), then .cpu() each output;
- busy_before: busy regions, then the gather, then .cpu() (the gather queues behind the regions: the bound when a
  round's gathers are launched behind work).

Rows -> <out>/probe_d2h.jsonl, a summary -> <out>/probe_d2h_summary.json (and stdout).

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.probe_d2h --out DIR [--reps 8] [--busy-ms 60]
    python -m ... --dry   (CPU stand-in: plain torch on the host, for the CPU test)

Exit status: 0 with every case's readings; 1 when a case raised (the others still ran: summary `errors`); 2 when
setup failed (NRT load, compile: summary ok false, no readings). Submit it under `set -o pipefail` when its output is
piped (j263's crash exited 0 through `| tee`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import statistics
import threading
import time

import torch

LAYERS, CHUNK, NB = 13, 64, 256  # QSA layers, blocks per gather, pool blocks per layer
K_ROW, COMP_ROW = (32, 1, 256), (8, 128)
BF = torch.bfloat16


class GilProbe:
    """A Python thread counting while it holds the GIL: its count advances during a call that releases the GIL."""

    def __init__(self):
        self.n, self.stop = 0, False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while not self.stop:
            self.n += 1

    def close(self):
        self.stop = True
        self.t.join()


def _env(dry: bool):
    if dry:
        dev = torch.device("cpu")
        return dev, (lambda f: f), (lambda out: None)
    if not os.environ.get("NEURON_RT_ROOT_COMM_ID"):  # without one NRT refuses to load the backend's NEFFs (j263)
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{sk.getsockname()[1]}"
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    return rt.device(0), rt.compile, rt.wait


def _timed(fn, probe: GilProbe | None) -> tuple:
    n0, c0, t0 = probe.n if probe else 0, time.thread_time(), time.perf_counter()
    out = fn()
    t1, c1, n1 = time.perf_counter(), time.thread_time(), probe.n if probe else 0
    return out, 1e3 * (t1 - t0), 1e3 * (c1 - c0), (n1 - n0) if probe else None


def _pct(xs):
    xs = sorted(xs)
    if not xs:
        return None
    return dict(p50=round(statistics.median(xs), 4), p90=round(xs[int(0.9 * (len(xs) - 1))], 4),
                max=round(xs[-1], 4), mean=round(sum(xs) / len(xs), 4), n=len(xs))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR") or "probe_d2h_out")
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--busy-ms", type=float, default=60.0)
    ap.add_argument("--mm", type=int, default=8192, help="busy region: [mm, mm] @ [mm, mm] bf16, chained")
    ap.add_argument("--chain", type=int, default=8, help="matmuls per busy region")
    ap.add_argument("--dry", action="store_true", help="CPU stand-in (no device): the CPU test")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    try:
        return _main(a)
    except Exception as e:  # setup (NRT load, compile) or the summary failed: no readings, and the exit says so
        import traceback

        traceback.print_exc()
        with open(os.path.join(a.out, "probe_d2h_summary.json"), "w") as fh:
            json.dump(dict(ok=False, error=f"{type(e).__name__}: {e}"), fh, indent=1)
        print(f"probe_d2h: FAILED before any reading: {type(e).__name__}: {e}", flush=True)
        return 2


def _main(a) -> int:
    rows_path = os.path.join(a.out, "probe_d2h.jsonl")
    dev, compile_fn, wait = _env(a.dry)
    t_start = time.perf_counter()
    g = torch.Generator().manual_seed(0)
    pools = []
    for _ in range(LAYERS):
        for row in (K_ROW, K_ROW, COMP_ROW):
            pools.append((torch.rand((NB, *row), generator=g) - 0.5).to(BF).to(dev))
    idx_host = torch.randperm(NB, generator=g)[:CHUNK].to(torch.int64)

    def take_fn(ps, idx):
        return tuple(p.index_select(0, idx) for p in ps)

    def busy_fn(x, w):
        for _ in range(a.chain):
            x = (x @ w) * 0.5
        return x

    def cat_fn(*ts):
        return torch.cat([t.reshape(-1) for t in ts])

    take = compile_fn(take_fn)
    busy = compile_fn(busy_fn)
    cat = compile_fn(cat_fn)
    x = (torch.rand(a.mm, a.mm, generator=g) * 0.01).to(BF).to(dev)
    w = (torch.rand(a.mm, a.mm, generator=g) * 0.01).to(BF).to(dev)
    t0 = time.perf_counter()
    wait(take(pools, idx_host.to(dev)))
    wait(busy(x, w))
    wait(cat(*take(pools, idx_host.to(dev))))
    compile_s = time.perf_counter() - t0
    walls = []
    for _ in range(3):  # one busy region's wall (synced)
        t0 = time.perf_counter()
        wait(busy(x, w))
        walls.append(1e3 * (time.perf_counter() - t0))
    region_ms = min(walls)
    n_busy = max(1, math.ceil(a.busy_ms / max(region_ms, 1e-3)))
    sizes = [p.numel() * p.element_size() // NB * CHUNK for p in pools]
    host = [torch.empty((CHUNK, *p.shape[1:]), dtype=BF) for p in pools]  # resident destinations
    for h in host:
        h.zero_()
    probe = None  # GilProbe in the *_gil cases only
    rows = []

    def record(case, rep, i, nbytes, wall, cpu, gil, extra=None):
        r = dict(case=case, rep=rep, i=i, mb=round(nbytes / 1e6, 4), wall_ms=round(wall, 4), cpu_ms=round(cpu, 4),
                 gil_ticks=gil, **(extra or {}))
        rows.append(r)

    def read_all(case, rep, outs, t_ref=None, copy_into=False):
        t_first = None
        for i, t in enumerate(outs):
            if copy_into:
                _, wall, cpu, gil = _timed(lambda t=t, i=i: host[i].copy_(t), probe)
            else:
                _, wall, cpu, gil = _timed(lambda t=t: t.cpu(), probe)
            now = time.perf_counter()
            t_first = t_first or now
            record(case, rep, i, sizes[i], wall, cpu, gil,
                   None if t_ref is None else dict(t_done_ms=round(1e3 * (now - t_ref), 3)))
        return t_first

    errors = []

    def case_idle(rep):  # the gathers done, nothing else queued
        outs = take(pools, idx_host.to(dev))
        wait(outs)
        read_all("idle", rep, outs)

    def case_idle_copy_into(rep):
        outs = take(pools, idx_host.to(dev))
        wait(outs)
        read_all("idle_copy_into", rep, outs, copy_into=True)

    def case_idle_whole_chunk(rep):
        whole = cat(*take(pools, idx_host.to(dev)))
        wait(whole)
        _, wall, cpu, gil = _timed(lambda: whole.cpu(), probe)
        record("idle_whole_chunk", rep, 0, whole.numel() * 2, wall, cpu, gil)

    def case_busy_after(rep, name="busy_after"):  # gathers done, then >= busy_ms of regions in flight
        outs = take(pools, idx_host.to(dev))
        wait(outs)
        t_ref = time.perf_counter()
        bo = [busy(x, w) for _ in range(n_busy)]
        read_all(name, rep, outs, t_ref)
        wait(bo[-1])
        rows[-1]["busy_done_ms"] = round(1e3 * (time.perf_counter() - t_ref), 3)

    def case_busy_engine_order(rep):  # the gather then the regions, launched back to back
        t_ref = time.perf_counter()
        outs = take(pools, idx_host.to(dev))
        bo = [busy(x, w) for _ in range(n_busy)]
        read_all("busy_engine_order", rep, outs, t_ref)
        wait(bo[-1])
        rows[-1]["busy_done_ms"] = round(1e3 * (time.perf_counter() - t_ref), 3)

    def case_busy_before(rep):  # the regions, then the gather queued behind them
        t_ref = time.perf_counter()
        bo = [busy(x, w) for _ in range(n_busy)]
        outs = take(pools, idx_host.to(dev))
        read_all("busy_before", rep, outs, t_ref)
        wait(bo[-1])
        rows[-1]["busy_done_ms"] = round(1e3 * (time.perf_counter() - t_ref), 3)

    def case_idle_gil(rep):
        outs = take(pools, idx_host.to(dev))
        wait(outs)
        read_all("idle_gil", rep, outs)

    def run(name, fn, rep):  # a failing case is recorded and the others still run; main then exits 1
        try:
            fn(rep)
        except Exception as e:  # noqa: BLE001
            errors.append(dict(case=name, rep=rep, error=f"{type(e).__name__}: {e}"))
            print(f"probe_d2h: case {name} rep {rep} failed: {type(e).__name__}: {e}", flush=True)

    plain = [("idle", case_idle), ("idle_copy_into", case_idle_copy_into),
             ("idle_whole_chunk", case_idle_whole_chunk), ("busy_after", case_busy_after),
             ("busy_engine_order", case_busy_engine_order), ("busy_before", case_busy_before)]
    try:
        for rep in range(a.reps):
            for name, fn in plain:
                run(name, fn, rep)
        probe = GilProbe()  # does .cpu() release the GIL (another Python thread runs during the DMA)?
        for rep in range(a.reps):
            run("idle_gil", case_idle_gil, rep)
            run("busy_after_gil", lambda r: case_busy_after(r, "busy_after_gil"), rep)
    finally:
        if probe is not None:
            probe.close()
    with open(rows_path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    summ = dict(device=str(dev), dry=a.dry, compile_s=round(compile_s, 1), busy_region_ms=round(region_ms, 3),
                busy_regions_in_flight=n_busy, reps=a.reps, ok=not errors, errors=errors[:50],
                n_errors=len(errors), cases={})
    for case in ("idle", "idle_copy_into", "idle_whole_chunk", "busy_after", "busy_engine_order", "busy_before",
                 "idle_gil", "busy_after_gil"):
        rs = [r for r in rows if r["case"] == case]
        big = [r for r in rs if r["mb"] >= 1.0]
        small = [r for r in rs if r["mb"] < 1.0]
        per_rep = {}
        for r in rs:
            per_rep.setdefault(r["rep"], []).append(r)
        summ["cases"][case] = dict(
            wall_ms_1mib=_pct([r["wall_ms"] for r in big]), wall_ms_128kib=_pct([r["wall_ms"] for r in small]),
            ms_per_mb=_pct([r["wall_ms"] / r["mb"] for r in big]),
            cpu_share=_pct([r["cpu_ms"] / r["wall_ms"] for r in rs if r["wall_ms"] > 0]),  # ~1: the thread copies
            gil_ticks_per_ms=_pct([r["gil_ticks"] / r["wall_ms"] for r in rs  # > 0: the GIL is released
                                   if r["wall_ms"] > 0 and r["gil_ticks"] is not None]),
            chunk_read_ms=_pct([sum(r["wall_ms"] for r in v) for v in per_rep.values()]),
            first_read_ms=_pct([v[0]["wall_ms"] for v in per_rep.values()]),
            busy_done_ms=_pct([v[-1].get("busy_done_ms") for v in per_rep.values() if v[-1].get("busy_done_ms")]),
            chunk_done_ms=_pct([v[-1].get("t_done_ms") for v in per_rep.values() if v[-1].get("t_done_ms")]))
    summ["wall_s"] = round(time.perf_counter() - t_start, 1)
    with open(os.path.join(a.out, "probe_d2h_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    print(json.dumps(summ), flush=True)
    if errors:
        print(f"probe_d2h: FAILED, {len(errors)} case runs raised (summary errors)", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
