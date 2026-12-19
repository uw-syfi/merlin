"""CPU overhead of plan 102's placement census (place_census.PlaceCensus) at a loaded prefill pool's scale.

  python -m merlin.serving.qwen3_8_flash_next.service.tests.bench_place_census [--samples <state_samples.jsonl>]

Two costs land on the prefill leader's main thread per carrying step: the census itself (PlaceCensus.step after the
step-trace row) and, once per stats push (pd_rank: every STATS_PERIOD_S = 0.5 s, i.e. about once per ~0.8 s loaded
step), the pickling of the extra fields in the TRACE_STATS rows the push carries (the outbox Queue pickles the stats;
the router's /state then serializes them as JSON). The state is a j675-like loaded pool: 4 groups of 16 seats (held,
prefilling, admitted-not-started), `--waiting` queued requests (default 40: j675's schedulers held ~31-38) with memoized
device / host matches, ~75k-token prompts. With --samples, the step-trace rows are a served run's (the census fields
are added to them), else synthetic rows of the same width.
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import statistics
import time
from types import SimpleNamespace

from merlin.serving.qwen3_8_flash_next.service.agentx_scheduler import AgentXScheduler, Seq
from merlin.serving.qwen3_8_flash_next.service.pd_prefill_sched import TRACE_STATS
from merlin.serving.qwen3_8_flash_next.service.place_census import PlaceCensus


def loaded_pool(G: int, seats: int, waiting: int, free: int, seed: int = 0):
    rng = random.Random(seed)
    prompt = [7] * 75_000  # only len() is read
    rid = [0]

    def seq(target):
        rid[0] += 1
        s = Seq(dict(rid=rid[0], request_id=f"r{rid[0]}", prompt=prompt, max_new=0, ignore_eos=True, eos=[],
                     affinity=None), 0)
        s.target = target
        return s

    running = [[] for _ in range(G)]
    for g in range(G):
        for i in range(seats):
            s = seq(g)
            s.depth = rng.randrange(0, 70_000)
            kind = i % 4  # held (prompt done) / prefilling / admitted-not-started
            s.done_prompt = len(prompt) if kind < 2 else (s.depth + 4096 if kind == 2 else s.depth)
            running[g].append(s)
    wait = []
    for i in range(waiting):
        g = None if i < free else rng.randrange(G)
        s = seq(g)
        for gg in range(G):
            dev = SimpleNamespace(depth=rng.randrange(0, 70_000)) if rng.random() < 0.7 else None
            host = SimpleNamespace(depth=rng.randrange(0, 74_000)) if rng.random() < 0.5 else None
            s.memo[gg] = [1, dev, 1, host]
        wait.append(s)
    return SimpleNamespace(waiting=wait, running=running, host_gain_ok=AgentXScheduler.host_gain_ok)


def bench_step(G: int, T: int, seats: int, waiting: int, free: int, n: int) -> dict:
    sched = loaded_pool(G, seats, waiting, free)
    census = PlaceCensus(G, T, seats)
    rows = [4096, 1800, 0, 2600][:G] + [0] * max(0, G - 4)
    ts = []
    for _ in range(n):
        row = dict(chips=[[1, r, 60_000] for r in rows])
        t0 = time.perf_counter()
        census.step(sched, row)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return dict(mean_us=round(1e6 * statistics.fmean(ts), 2), p50_us=round(1e6 * ts[len(ts) // 2], 2),
                p99_us=round(1e6 * ts[int(0.99 * len(ts))], 2), max_us=round(1e6 * ts[-1], 2), n=n,
                row_fields=dict((k, row[k]) for k in ("pc", "pc_free", "pc_mov", "pc_use")))


def trace_rows(samples: str | None, G: int) -> list:
    if samples:
        out = []
        with open(samples) as f:
            for line in f:
                st = json.loads(line)
                for pool in sorted(st.get("prefill") or {}):
                    out.extend(st["prefill"][pool].get("step_trace") or [])
                if len(out) >= TRACE_STATS:
                    return out[:TRACE_STATS]
        if out:
            return (out * (TRACE_STATS // len(out) + 1))[:TRACE_STATS]
    row = {f"f{i}": round(random.random() * 1000, 3) for i in range(60)}
    row["chips"] = [[1, 4096, 60_000] for _ in range(G)]
    return [dict(row) for _ in range(TRACE_STATS)]


def bench_push(rows: list, extra: dict, n: int) -> dict:
    base = [dict(r) for r in rows]
    more = [dict(r, **extra) for r in rows]

    def t(fn, obj):
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn(obj)
            ts.append(time.perf_counter() - t0)
        return statistics.median(ts)

    pk = lambda o: pickle.dumps(o, protocol=pickle.HIGHEST_PROTOCOL)  # noqa: E731 - multiprocessing.Queue's pickling
    js = lambda o: json.dumps(o, separators=(",", ":"))  # noqa: E731 - the router's /state and the job's samples
    p0, p1, j0, j1 = t(pk, base), t(pk, more), t(js, base), t(js, more)
    return dict(rows=len(rows), pickle_ms=round(1e3 * p0, 3), pickle_census_ms=round(1e3 * p1, 3),
                pickle_extra_ms=round(1e3 * (p1 - p0), 3), json_ms=round(1e3 * j0, 3),
                json_census_ms=round(1e3 * j1, 3), json_extra_ms=round(1e3 * (j1 - j0), 3),
                bytes_json=len(js(base)), bytes_json_census=len(js(more)))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", help="a served run's state_samples.jsonl (step-trace rows to widen)")
    ap.add_argument("--groups", type=int, default=4)
    ap.add_argument("--T", type=int, default=4096)
    ap.add_argument("--seats", type=int, default=16)
    ap.add_argument("--waiting", type=int, default=40)
    ap.add_argument("--free", type=int, default=6)
    ap.add_argument("-n", type=int, default=20000)
    a = ap.parse_args(argv)
    step = bench_step(a.groups, a.T, a.seats, a.waiting, a.free, a.n)
    push = bench_push(trace_rows(a.samples, a.groups), step.pop("row_fields"), max(50, a.n // 100))
    print(json.dumps(dict(step=step, push=push, setup=vars(a)), indent=1))


if __name__ == "__main__":
    main()
