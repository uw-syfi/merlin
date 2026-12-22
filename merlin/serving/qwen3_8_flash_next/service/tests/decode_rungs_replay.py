"""Plan 100 (service/decode_rungs.py): job 679's decode occupancy replayed under the pool-wide rung and the placement
cap, against the base (fixed B24, every turn on its chip of choice). An estimate from saved artifacts, not a result.

Fixture (data/j679_decode_requests.json.gz, `extract` from j679's requests.jsonl, state_samples.jsonl, state_final.json
and the AIPerf export): every request the decode pool imported (tokens > 1: 3,459) as [session, t_first, t_finish,
tokens, prompt tokens] (times in s from the AIPerf profiling start), the pool's import counters, and the state
samples' per-group running counts (the replay's check).

Model (open loop: j679's first-token times are the arrivals):
- a request joins its group at its first-token time and runs ceil((tokens - 1) / AL) decode steps (synthetic
  acceptance at AL 2.32; y1 came with the import); at most 24 run per group, the rest wait FIFO on the group;
- placement: the chip of choice is the group of the session's previous decode turn (its retained prefix: the
  deepest match), else the least loaded; under the policy, DecodeRungs.place (the scheduler's code) over loads =
  running + queued. j679 had more c_d hits than session turns explain (prefixes shared across sessions), so the base
  replay is more even than j679 was: the check against the state samples shows how much;
- each step's B: B24 (base), or DecodeRungs.step (the scheduler's code) on the step's largest group;
- each step lasts P(B) + E: P the bench loop period at B (j682 / j676 import-arm loop at 0 MB: B12 57.17, B16 64.26,
  B24 82.29 ms), E the served excess over the bench, held constant (default 93.2 - 82.29 = 10.91 ms: j679's served
  mean against j676's B24 loop); `proportional` scales P(B) by 93.2 / 82.29 instead (a bound: host work that
  scales with the step);
- a diverted turn whose chip of choice held its session loses that c_d hit; its extra transfer is priced at j679's
  mean hit depth (cd_tokens / cd_hits) and staged bytes per transferred token (async_bytes / (prompt - cd_tokens));
- per phase, besides the decode rate once admitted (tok/s/user), the wait for a seat (admission - first token: the
  next step boundary, longer only when the group is full at max_seqs, e.g. the hard cap arm: B16 always, 16 seats per
  group) and the rate a user sees from the first token (tokens - 1) / (finish - first token).

Usage: python -m merlin.serving.qwen3_8_flash_next.service.tests.decode_rungs_replay [--extract <j679 01-command dir>]
"""

from __future__ import annotations

import argparse
import collections
import gzip
import heapq
import json
import math
import os
import statistics as st

from merlin.serving.qwen3_8_flash_next.service.decode_rungs import RUNG_HOLD, DecodeRungs

FIXTURE = os.path.join(os.path.dirname(__file__), "data", "j679_decode_requests.json.gz")
AL = 2.32
PERIODS = {12: 57.172, 16: 64.259, 24: 82.288}  # bench loop period (ms): j682 b12 / b16, j676 (B24), import arm @0 MB
SERVED_MS = 93.2  # j679's served decode period (the brief's mean)
PHASES = (("ramp 0-230 s", 0.0, 230.0), ("loaded 230-930 s", 230.0, 930.0), ("window 0-930 s", 0.0, 930.0))


def extract(job_dir: str) -> dict:
    """The fixture from a P/D E2E job's saved outputs (01-command)."""
    reqs = [json.loads(ln) for ln in open(os.path.join(job_dir, "service", "service", "requests.jsonl"))]
    prof = [json.loads(ln)["metadata"] for ln in open(os.path.join(job_dir, "agentx_run", "agentx",
                                                                  "profile_export.jsonl"))]
    pr = [m for m in prof if m.get("benchmark_phase") == "profiling"]
    t0 = min(m["request_start_ns"] for m in pr) / 1e9
    t1 = max(m["request_end_ns"] for m in pr) / 1e9
    sid = {}
    rows = []
    for r in sorted(reqs, key=lambda r: r["t_receive"]):
        if r["tokens"] <= 1:  # never imported by the decode pool (y1 from the prefill pool)
            continue
        end = r["t_finish"] or r["t_last_sent"] or r["t_cancel_ack"] or r["t_cancel_sent"]
        s = sid.setdefault(r["affinity"], len(sid))
        rows.append([s, round(r["t_first_token"] - t0, 3), round(end - t0, 3), r["tokens"], r["prompt_tokens"]])
    rows.sort(key=lambda x: (x[1], x[0]))
    fin = json.load(open(os.path.join(job_dir, "state_final.json")))
    pd = fin["replicas"][0]["stats"]["pools"]["decode"]["pd"]
    samples = []
    for ln in open(os.path.join(job_dir, "state_samples.jsonl")):
        x = json.loads(ln)
        g = (x.get("decode") or {}).get("groups")
        if g and -60 <= x["t"] - t0 <= t1 - t0 + 60:
            samples.append([round(x["t"] - t0, 1), [v[0] for v in g]])
    prompt = sum(x[4] for x in rows)
    return dict(source=os.path.basename(os.path.dirname(os.path.normpath(job_dir))), window_s=round(t1 - t0, 1),
                cd=dict(imported=pd["imported"], hits=pd["cd_hits"], full=pd["full_transfers"],
                        tokens=pd["cd_tokens"], async_bytes=pd["async_bytes"], prompt_tokens=prompt),
                fields=["session", "t_first", "t_finish", "tokens", "prompt"], requests=rows, samples=samples)


def load(path: str = FIXTURE) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def _q(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else None


def simulate(fx: dict, ladder=(24,), place: bool = False, hold: int = RUNG_HOLD, slack: int = 0,
             periods=None, served_ms: float = SERVED_MS, proportional: bool = False, groups: int = 8,
             max_seqs: int = 24, al: float = AL, rungs: bool = True) -> dict:
    """One replay (module docstring). ladder: the decode buckets; rungs: the rung follows DecodeRungs (else
    pick_bucket every step, hold 1); place: the placement cap. Returns the per-phase report."""
    P = dict(PERIODS if periods is None else periods)
    if proportional:
        dur = {b: P[b] * served_ms / P[24] for b in ladder}
    else:
        dur = {b: P[b] + served_ms - P[24] for b in ladder}
    ru = DecodeRungs(ladder, groups, hold=hold if rungs else 1, slack=slack)
    R = fx["requests"]
    n = len(R)
    steps_of = [max(1, math.ceil((r[3] - 1) / al)) for r in R]
    heap = [[] for _ in range(groups)]
    queue = [collections.deque() for _ in range(groups)]
    home, start, end = {}, [None] * n, [None] * n
    lost = 0
    log = []  # per step: (t, B, nmax, running, offered: running + waiting for a seat)
    sample_occ = []
    si = 0
    samples = fx.get("samples") or []
    t, step, i = R[0][1], 0, 0
    while i < n or any(heap) or any(queue):
        if not any(heap) and not any(queue) and t < R[i][1]:
            t = R[i][1]
        while i < n and R[i][1] <= t:
            s = R[i][0]
            h = home.get(s)
            loads = [len(heap[g]) + len(queue[g]) for g in range(groups)]
            keys = [(-1 if g == h else 0, loads[g], g) for g in range(groups)]
            if place:
                g = ru.place(keys, loads)
                if h is not None and g != h:
                    lost += 1
            else:
                g = min(range(groups), key=keys.__getitem__)
            home[s] = g
            queue[g].append(i)
            i += 1
        for g in range(groups):
            while queue[g] and len(heap[g]) < max_seqs:
                j = queue[g].popleft()
                heapq.heappush(heap[g], (step + steps_of[j], j))
                start[j] = t
        while si < len(samples) and samples[si][0] <= t:
            sample_occ.append((samples[si], [len(x) for x in heap]))
            si += 1
        if not any(heap):
            continue
        nmax = max(len(x) for x in heap)
        B = ru.step(nmax)
        log.append((t, B, nmax, sum(len(x) for x in heap), sum(len(x) for x in heap) + sum(len(q) for q in queue)))
        t += dur[B] / 1e3
        step += 1
        for g in range(groups):
            while heap[g] and heap[g][0][0] <= step:
                end[heapq.heappop(heap[g])[1]] = t
    cd = fx["cd"]
    mean_cd = cd["tokens"] / cd["hits"]
    bpt = cd["async_bytes"] / (cd["prompt_tokens"] - cd["tokens"])
    out = dict(ladder=list(ladder), place=place, hold=hold if rungs else 1, slack=slack, proportional=proportional,
               step_ms={str(b): round(v, 2) for b, v in dur.items()}, phases={},
               placement=dict(ru.counters, lost_hits=lost, imports=n, lost_share=round(lost / n, 4),
                              extra_tokens=round(lost * mean_cd), extra_bytes=round(lost * mean_cd * bpt),
                              extra_bytes_share=round(lost * mean_cd * bpt / cd["async_bytes"], 4)))
    for name, lo, hi in PHASES:
        lg = [x for x in log if lo <= x[0] < hi]
        if not lg:
            continue
        span = [(x[0], (log[k + 1][0] if k + 1 < len(log) else x[0] + dur[x[1]] / 1e3)) for k, x in enumerate(log)
                if lo <= x[0] < hi]
        mix = collections.Counter(x[1] for x in lg)
        nm = [x[2] for x in lg]
        sw = sum(1 for a, b in zip(lg, lg[1:]) if a[1] != b[1])
        secs = sum(b - a for a, b in span)
        tps = [(R[j][3] - 1) / (end[j] - start[j]) for j in range(n)
               if lo <= R[j][1] < hi and end[j] is not None and end[j] > start[j] and R[j][3] > 1]
        done = [j for j in range(n) if lo <= R[j][1] < hi and end[j] is not None and start[j] is not None]
        waits = [start[j] - R[j][1] for j in done]
        e2e = [(R[j][3] - 1) / (end[j] - R[j][1]) for j in done if end[j] > R[j][1] and R[j][3] > 1]
        out["phases"][name] = dict(
            steps=len(lg), seconds=round(secs, 1),
            mean_step_ms=round(1e3 * secs / len(lg), 2),
            rung_steps={str(b): mix.get(b, 0) for b in ladder},
            nmax=dict(mean=round(st.mean(nm), 2), p50=_q(nm, 0.5), p90=_q(nm, 0.9), max=max(nm),
                      le12=round(sum(1 for v in nm if v <= 12) / len(nm), 3),
                      le16=round(sum(1 for v in nm if v <= 16) / len(nm), 3)),
            running_mean=round(st.mean(x[3] for x in lg), 1), switches=sw,
            offered_over_16_per_group=round(sum(1 for x in lg if x[4] > 16 * groups) / len(lg), 3),
            switches_per_min=round(60 * sw / max(secs, 1e-9), 2),
            requests=len(tps), tok_s_user_mean=round(st.mean(tps), 2) if tps else None,
            tok_s_user_p50=round(st.median(tps), 2) if tps else None,
            seat_wait_s=dict(mean=round(st.mean(waits), 3), p90=round(_q(waits, 0.9), 3), p99=round(_q(waits, 0.99), 3),
                             max=round(max(waits), 3), over_1s=sum(1 for w in waits if w > 1.0),
                             over_5s=sum(1 for w in waits if w > 5.0), requests=len(waits)) if waits else None,
            tok_s_user_from_first_mean=round(st.mean(e2e), 2) if e2e else None,
            tok_s_user_from_first_p50=round(st.median(e2e), 2) if e2e else None)
    if sample_occ:  # the replay's groups at j679's state samples (base only: the check of the placement model)
        out["samples"] = [dict(t=s[0], j679_sum=sum(s[1]), j679_max=max(s[1]), replay_sum=sum(o), replay_max=max(o))
                          for s, o in sample_occ if 0 <= s[0] <= 930]
    return out


ARMS = (
    ("base: B24, chip of choice", dict(ladder=(24,))),
    ("ladder 16/24, no hysteresis, chip of choice", dict(ladder=(16, 24), rungs=False)),
    ("ladder 16/24, hold {hold}, chip of choice", dict(ladder=(16, 24))),
    ("ladder 16/24, hold {hold}, placement cap", dict(ladder=(16, 24), place=True)),
    ("ladder 12/16/24, hold {hold}, placement cap", dict(ladder=(12, 16, 24), place=True)),
    ("hard cap: B16 always, 16 seats per group, chip of choice", dict(ladder=(16,), max_seqs=16)),
)


def run_arms(fx, proportional=False, slack=0, hold=RUNG_HOLD):
    return [(name.format(hold=hold), simulate(fx, proportional=proportional, slack=slack, hold=hold, **kw))
            for name, kw in ARMS]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--extract", default="", help="write the fixture from this job's 01-command directory")
    ap.add_argument("--fixture", default=FIXTURE)
    ap.add_argument("--proportional", action="store_true")
    ap.add_argument("--slack", type=int, default=0)
    ap.add_argument("--hold", type=int, default=RUNG_HOLD)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.extract:
        fx = extract(a.extract)
        with gzip.open(a.fixture, "wt") as f:
            json.dump(fx, f, separators=(",", ":"))
        print(f"wrote {a.fixture}: {len(fx['requests'])} requests, {len(fx['samples'])} samples")
        return 0
    fx = load(a.fixture)
    res = run_arms(fx, proportional=a.proportional, slack=a.slack, hold=a.hold)
    if a.json:
        print(json.dumps(res, indent=1))
        return 0
    for name, r in res:
        pl = r["placement"]
        print(f"== {name}  (step ms {r['step_ms']}; diverted {pl['diverted']}, lost c_d hits {pl['lost_hits']} "
              f"= {100 * pl['lost_share']:.1f}% of imports, +{pl['extra_bytes'] / 1e9:.1f} GB staged "
              f"(+{100 * pl['extra_bytes_share']:.1f}%))")
        for ph, x in r["phases"].items():
            w = x["seat_wait_s"] or {}
            print(f"   {ph:18s} steps {x['steps']:6d} mean step {x['mean_step_ms']:6.2f} ms  rungs {x['rung_steps']}  "
                  f"largest group mean {x['nmax']['mean']:5.2f} p50 {x['nmax']['p50']} p90 {x['nmax']['p90']} "
                  f"(<=16: {100 * x['nmax']['le16']:.0f}%)  switches/min {x['switches_per_min']:.2f}  "
                  f"tok/s/user mean {x['tok_s_user_mean']} p50 {x['tok_s_user_p50']}  from first token: mean "
                  f"{x['tok_s_user_from_first_mean']} p50 {x['tok_s_user_from_first_p50']}  seat wait s mean "
                  f"{w.get('mean')} p99 {w.get('p99')} max {w.get('max')} (>1 s: {w.get('over_1s')}, >5 s: "
                  f"{w.get('over_5s')} of {w.get('requests')})  offered > 16/group: "
                  f"{100 * x['offered_over_16_per_group']:.0f}% of steps")
        if "samples" in r and name.startswith("base"):
            s = r["samples"]
            print("   check at j679's state samples (sum / largest group): " + ", ".join(
                f"{x['t']:.0f}s {x['j679_sum']}/{x['j679_max']} vs {x['replay_sum']}/{x['replay_max']}" for x in s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
