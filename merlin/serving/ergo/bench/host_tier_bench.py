"""What the KV host tier's memory costs a serving step, host side only (no device): ms per page and the step's stall.

    python -m merlin.serving.ergo.bench.host_tier_bench --out <dir> --ranks 64 --gib 4 [--fill-cache <dir of big files>]

Four arms, each in fresh processes: the tier grows inside the steps (as before) or is reserved at start-up
(`HostArena.reserve`), and THP_MEM_ALLOC_ENABLE is set for the process (as before) or not.
  grow+thp   as C32 served before        reserve+thp   only the reserve changed
  grow       only the variable changed   reserve       as C32 serves now
The ranks start every step together. A step copies `--pages` new global pages (528 KiB) into the tier and as many
others back out, and allocates, fills and frees one temporary of `--temp-mib` (a stand-in for the step's own host
tensors, size assumed); then it sleeps `--gap-ms` (the device's part). A step costs what its slowest rank costs.

The effect needs a host whose free memory is page cache. An arm that starts with more than `--free-gib` of MemFree reads
the files under --fill-cache first; without it the arm is marked `free_memory`. PSI and /proc/vmstat are host-wide.
The run stops (rc 5) when MemAvailable would fall or falls below --floor-gib."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import sys
import time
from pathlib import Path

GIB = 2**30
ARMS = {"grow+thp": (False, True), "grow": (False, False), "reserve+thp": (True, True), "reserve": (True, False)}
VMSTAT = ("compact_stall", "compact_fail", "compact_success", "compact_migrate_scanned", "thp_fault_alloc",
          "thp_fault_fallback", "allocstall_normal", "allocstall_movable", "pgscan_direct", "pgsteal_direct", "pgscan_kswapd")


def meminfo() -> dict:
    with open("/proc/meminfo") as f:
        return {ln.split(":")[0]: int(ln.split()[1]) * 1024 for ln in f}


def counters() -> dict:
    with open("/proc/vmstat") as f:
        out = {k: int(v) for k, v in (ln.split() for ln in f) if k in VMSTAT}
    with open("/proc/pressure/memory") as f:
        out.update({f"psi_{ln.split()[0]}_s": int(ln.rsplit("=", 1)[1]) / 1e6 for ln in f})
    return out


def rank_main(r: int, a, arm: str, bar, q) -> None:
    import torch

    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    torch.set_num_threads(1)
    reserve, _ = ARMS[arm]

    class Old(NO.HostArena):
        """Chunks as they were: torch's allocator, zeroed on first use, a tensor per part."""

        def _grow(self):
            self.chunks.append([torch.empty((sh[0], self.CH * sh[1]) + tuple(sh[2:]), dtype=dt).zero_()
                                for sh, dt in self.per_page])
    per = [((16, NO.PAGE, 128), torch.uint8)] * 2 + [((16, NO.PAGE), torch.float32)] * 2  # a global FP8 page
    A = (NO.HostArena if reserve else Old)(per, [a.pages])
    steps = int(a.gib * GIB / (a.pages * A.page_bytes))
    t = time.perf_counter()
    if reserve:
        A.reserve(steps * a.pages)
    start_s = time.perf_counter() - t
    stg, rows = A.staging(a.pages), []
    for s in range(steps):
        bar.wait(600)
        n0 = len(A.chunks)
        t0 = time.perf_counter()
        slots = [A.alloc(s * a.pages + i) for i in range(a.pages)]
        t1 = time.perf_counter()
        A.put(slots, stg)
        A.get([(x * 7919) % ((s + 1) * a.pages) for x in slots], stg)
        t2 = time.perf_counter()
        if a.temp_mib:
            x = torch.zeros(int(a.temp_mib * 2**20), dtype=torch.uint8)
            x.add_(1)
            del x
        t3 = time.perf_counter()
        rows.append((t1 - t0, t2 - t1, t3 - t2, len(A.chunks) - n0))
        time.sleep(a.gap_ms / 1e3)
    bar.wait(600)
    q.put((r, start_s, rows))


def fill_cache(a) -> None:
    """Read files until MemFree is small (page cache only: nothing is dropped, no setting is changed)."""
    if not a.fill_cache:
        return
    files = sorted((f for f in Path(a.fill_cache).rglob("*") if f.is_file()), key=lambda f: -f.stat().st_size)
    buf, t0, n = bytearray(64 * 2**20), time.time(), 0
    for f in files:
        with open(f, "rb", buffering=0) as h:
            while k := h.readinto(buf):
                n += k
                if meminfo()["MemFree"] <= a.free_gib * GIB or time.time() - t0 > a.fill_s:
                    print(f"  read {n / GIB:.0f} GiB in {time.time() - t0:.0f} s, MemFree {meminfo()['MemFree'] / GIB:.0f} GiB",
                          flush=True)
                    return


def run_arm(arm: str, a) -> dict:
    if meminfo()["MemFree"] > a.free_gib * GIB:
        fill_cache(a)
    m0 = meminfo()
    need = a.ranks * (a.gib + 0.6) * GIB
    if m0["MemAvailable"] - need < a.floor_gib * GIB:
        raise MemoryError(f"{arm}: {need / GIB:.0f} GiB would leave less than {a.floor_gib} GiB available "
                          f"({m0['MemAvailable'] / GIB:.0f} GiB now)")
    os.environ.pop("THP_MEM_ALLOC_ENABLE", None)
    if ARMS[arm][1]:
        os.environ["THP_MEM_ALLOC_ENABLE"] = "1"
    os.environ.update(OMP_NUM_THREADS="1", ERGO_KV_SLAB="1")
    ctx = mp.get_context("spawn")
    bar, q = ctx.Barrier(a.ranks), ctx.Queue()
    c0, t0 = counters(), time.time()
    ps = [ctx.Process(target=rank_main, args=(r, a, arm, bar, q), daemon=True) for r in range(a.ranks)]
    for p in ps:
        p.start()
    res, low = {}, m0["MemAvailable"]
    try:
        while len(res) < a.ranks:
            low = min(low, meminfo()["MemAvailable"])
            if low < a.floor_gib * GIB:
                raise MemoryError(f"{arm}: MemAvailable fell to {low / GIB:.0f} GiB")
            if any(p.exitcode not in (None, 0) for p in ps):
                raise RuntimeError(f"{arm}: a rank died")
            try:
                r, s, rows = q.get(timeout=0.2)
                res[r] = (s, rows)
            except queue.Empty:
                pass
        c1, wall = counters(), time.time() - t0
    finally:
        for p in ps:
            if len(res) < a.ranks:
                p.kill()
            p.join()
    steps = list(zip(*(rows for _, rows in res.values())))  # [step][rank]
    ms = sorted(1e3 * max(sum(x[:3]) for x in st) for st in steps)
    chunk = sorted(1e3 * x[0] / x[3] for st in steps for x in st if x[3])

    def pct(v, p):
        return round(v[min(len(v) - 1, int(p * len(v)))], 2) if v else None
    return dict(arm=arm, free_gib=round(m0["MemFree"] / GIB, 1), free_memory=m0["MemFree"] > 2 * a.free_gib * GIB,
                lowest_available_gib=round(low / GIB), wall_s=round(wall, 1),
                start_s=round(max(s for s, _ in res.values()), 2), steps=len(steps),
                step_ms=dict(p50=pct(ms, .5), p90=pct(ms, .9), max=pct(ms, 1), mean=round(sum(ms) / len(ms), 2)),
                part_ms={k: round(1e3 * sum(max(x[i] for x in st) for st in steps) / len(steps), 2)
                         for i, k in enumerate(("alloc", "copy", "temporary"))},
                ms_per_page=round(sum(1e3 * max(x[0] + x[1] for x in st) for st in steps) / len(steps) / (2 * a.pages), 4),
                chunk_ms=dict(n=len(chunk), p50=pct(chunk, .5), p90=pct(chunk, .9), max=pct(chunk, 1)),
                host={k: round(c1[k] - c0[k], 2) for k in c0})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--ranks", type=int, default=64)
    ap.add_argument("--gib", type=float, default=4.0, help="tier per rank")
    ap.add_argument("--pages", type=int, default=62)
    ap.add_argument("--temp-mib", type=float, default=16.0)
    ap.add_argument("--gap-ms", type=float, default=100.0)
    ap.add_argument("--arms", default="grow+thp,reserve,grow,reserve+thp")
    ap.add_argument("--fill-cache", default="")
    ap.add_argument("--free-gib", type=float, default=12.0)
    ap.add_argument("--fill-s", type=float, default=600.0)
    ap.add_argument("--floor-gib", type=float, default=400.0)
    a = ap.parse_args(argv)
    out = dict(args=vars(a), thp={k: Path(f"/sys/kernel/mm/transparent_hugepage/{k}").read_text().strip()
                                  for k in ("enabled", "defrag")}, arms=[])
    rc = 0
    for arm in a.arms.split(","):
        try:
            out["arms"].append(run_arm(arm, a))
        except (MemoryError, RuntimeError) as e:
            print(f"STOP: {e}", flush=True)
            out["stopped"], rc = str(e), 5
            break
        print(json.dumps(out["arms"][-1]), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "host_tier_bench.json").write_text(json.dumps(out, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
