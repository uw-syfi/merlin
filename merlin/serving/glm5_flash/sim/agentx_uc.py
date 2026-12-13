"""Seeded uncapped AgentX workload (`--trace agentx-uc`) and the harness's measurement window for the replay.

Calibration 001's generator, kept so its frozen predictions reproduce; calibration 002 replays the harness's own run from
the corpus instead (`agentx_harness.py`, `--trace agentx-corpus`). Against glm5-trn2's measured windows (j17 / j37 / j40
/ j42) this generator: cuts the history on 10% of turns (P_DIVERGE; the first 48 corpus traces: 0.5% of same-stream
turns over 4,096 tokens keep < 97% of the previous prompt, 3.0% drop any 64-token block), draws outputs from the whole
corpus (p50 444) where the window's requests have p50 257, interpolates think times linearly (`log=False` below; mean
48 s against 36 s log-linear), and has no subagent fan-out or harness warm-up. Fixing the first three moves its seed
42-45 mean from 1,368 to 2,444 tok/s/chip (+47%, +24%, +3% alone).

The trace has the published statistics of the SemiAnalysis AgentX uncapped corpus that the `glm-agentx-uc-c32` task
replays (`semianalysisai/cc-traces-weka-062126` revision 23f152f6, all 98,827 requests; none of its content):
  - input tokens per request p10 32,704 / p50 142,016 / p90 549,504 / p99 863,471 / max 989,824 (30.0% > 262,144,
    11.1% > 524,288), ~95% of each prompt a prefix of the session's previous one;
  - output tokens p50 444 / p90 2,659 / p99 9,311 / p99.9 18,852; think time (end to next start) p10 1.23 s,
    p50 4.78 s, p90 120.6 s, capped at the harness's 300 s idle cap.

A session is a walk v = v0, v0 + dv, ... < v_end with v_end ~ U(0, 1) and length L = Q(1 - (1 - v)^2), Q the corpus
input quantile function (log-linear between the knots): sessions start small and grow, and the visit density in
u = 1 - (1 - v)^2 is uniform, so the request marginal is Q in expectation. dv = 0.0114 gives ~5.1% new tokens per turn
and ~44 turns per session. Each turn appends L_i - L_{i-1} fresh token ids; with probability 0.10 a turn first cuts
the history to U(0.80, 0.97) of its length (the prefix cache's divergence fallback). Measured over 20,000 sessions
(seed 42): p50 141,041 / p90 545,014, 30.2% > 262k, 11.0% > 524k, max 989,822, new-token share 5.13%.

The window follows the harness (`agentx profile --concurrency C --benchmark-duration 900 --benchmark-grace-period
30`, C the profile's bench_concurrency unless `lanes` says otherwise): each of C lanes first sends one warm-up turn,
cold, with its full history and 1 output token, drawn at u* ~ U(0, 1) of the request marginal (v* = 1 - sqrt(1 - u*),
the session then runs on to v_end ~ U(v*, 1)); the window opens when every lane's warm-up turn is done. Lanes then run
closed-loop (think time, then the next turn; a drained lane starts a fresh session); while no request is in flight
anywhere, the replay clock jumps so that the system idles at most 10 s (the scenario's system idle cap; at C1 it cuts
every long think). The headline counts prompt + output tokens of requests sent within the window and finished within
the window + grace, over (last counted completion, at least the window) - window start, per chip; the checkpoints
count the same tokens of the requests finished by each 300 s mark over that mark (what the harness's running totals
show live), and their P90 interactivity; TPOT per request = (last token - first token) / (output tokens - 1), as the harness's inter-token latency.
Not modeled: subagent fan-out inside a lane, the harness's cache-pressure warm-up requests, host / HTTP time.
Turns are generated on demand per lane, so no token lists are held ahead (32 x 1M ids at most in flight).
"""

from __future__ import annotations

import bisect
import math
import random
from typing import Any

from merlin.serving.glm5_flash.service import settings as S
from merlin.sim.schema import StepCostModel

from .sim_runner import Glm5SimRunner, _percentile

# (u, value) quantile knots of the corpus (all 98,827 requests)
IN_KNOTS = ((0.0, 448), (0.005, 704), (0.01, 2368), (0.02, 2944), (0.05, 3008), (0.10, 32704), (0.25, 64768),
            (0.50, 142016), (0.75, 310464), (0.90, 549504), (0.95, 682880), (0.99, 863471), (0.999, 961291),
            (1.0, 989824))
OUT_KNOTS = ((0.0, 1), (0.005, 9), (0.01, 14), (0.02, 22), (0.05, 76), (0.10, 107), (0.25, 192), (0.50, 444),
             (0.75, 1105), (0.90, 2659), (0.95, 4298), (0.99, 9311), (0.999, 18852), (1.0, 18852))
THINK_KNOTS = ((0.0, 0.2), (0.10, 1.23), (0.50, 4.78), (0.90, 120.56), (0.99, 300.0), (1.0, 300.0))
THINK_CAP_S = 300.0  # the harness's idle cap per tree
SYSTEM_IDLE_CAP_S = 10.0  # the harness's --system-idle-gap-cap-seconds (auto-set by the agentx scenario)
DV = 0.0114  # session walk step: ~5.1% new tokens per turn
P_DIVERGE = 0.10  # share of turns that first cut the history (the prefix cache's divergence fallback)
DIVERGE_KEEP = (0.80, 0.97)
MIN_PROMPT = 64
LANES = 32  # lanes of a profile without a bench_concurrency
WINDOW_S = 900.0
GRACE_S = 30.0
CHECKPOINT_S = 300.0  # the running tok/s/chip marks (and the runner's progress period)


def quantile(knots: tuple, u: float, *, log: bool = True) -> float:
    """Piecewise log-linear (or linear) quantile function through (u, value) knots."""
    us = [k[0] for k in knots]
    i = min(max(1, bisect.bisect_left(us, u)), len(knots) - 1)
    (u0, y0), (u1, y1) = knots[i - 1], knots[i]
    f = 0.0 if u1 == u0 else (u - u0) / (u1 - u0)
    if log:
        return math.exp(math.log(y0) + f * (math.log(y1) - math.log(y0)))
    return y0 + f * (y1 - y0)


def _length(v: float) -> int:
    return max(MIN_PROMPT, int(quantile(IN_KNOTS, 1.0 - (1.0 - v) ** 2)))


def session_lengths(rng: random.Random, dv: float = DV) -> list[int]:
    """One session's prompt lengths: v walks from U(0, dv) by dv while v < v_end ~ U(0, 1) (may be empty)."""
    v_end = rng.random()
    out, v = [], rng.random() * dv
    while v < v_end:
        out.append(_length(v))
        v += dv
    return out


def length_marginals(sessions: int = 20_000, seed: int = 42, *, dv: float = DV, p_div: float = P_DIVERGE) -> dict:
    """The request-length marginal and new-token share of `sessions` fresh sessions (lengths only, no token ids),
    with the lanes' divergence rule."""
    rng = random.Random(seed)
    lengths: list[int] = []
    new = total = 0
    for _ in range(sessions):
        prev = 0
        for i, n in enumerate(session_lengths(rng, dv)):
            keep = prev
            if i > 0 and rng.random() < p_div and prev > 4096:
                keep = int(prev * rng.uniform(*DIVERGE_KEEP))
            new += n - min(keep, n) if i > 0 else n
            total += n
            prev = n
            lengths.append(n)
    n_req = len(lengths)
    return {
        "requests": n_req,
        "p10": _percentile(lengths, 10.0), "p25": _percentile(lengths, 25.0), "p50": _percentile(lengths, 50.0),
        "p75": _percentile(lengths, 75.0), "p90": _percentile(lengths, 90.0), "p99": _percentile(lengths, 99.0),
        "max": max(lengths), "mean": sum(lengths) / n_req,
        "gt_262k": sum(x > 262144 for x in lengths) / n_req, "gt_524k": sum(x > 524288 for x in lengths) / n_req,
        "new_token_share": new / total,
    }


class AgentxUcLane:
    """One harness lane: sessions back to back. The first turn is the harness's warm-up turn, drawn from the request
    marginal (cold, full history, 1 output token, excluded from the window); turns are made on demand."""

    def __init__(self, seed: int, lane: int, *, dv: float = DV, p_div: float = P_DIVERGE) -> None:
        self.rng = random.Random(seed * 100003 + lane)
        self.lane, self.dv, self.p_div = lane, dv, p_div
        self.sessions = 0
        self.warm_pending = True
        self.lens: list[int] = []
        self.hist: list[int] = []
        self.i = 0
        self._warm_session()

    def _start(self, lens: list[int]) -> None:
        self.lens = lens
        self.sessions += 1
        self.hist = [100 + (self.lane * 1000 + self.sessions) % 50_000]  # per-session marker: disjoint prefixes
        self.i = 0

    def _warm_session(self) -> None:
        u = self.rng.random()
        v0 = 1.0 - math.sqrt(1.0 - u)
        v_end = self.rng.uniform(v0, 1.0)
        vs, v = [], v0
        while v < max(v_end, v0 + 1e-9):
            vs.append(v)
            v += self.dv
        self._start([_length(x) for x in vs])

    @property
    def session_id(self) -> int:
        return self.lane * 1000 + self.sessions

    def next(self) -> tuple[list[int], int, float, bool]:
        """The lane's next request: (prompt ids, max output tokens, think time before it in s, is the warm-up turn)."""
        rng = self.rng
        if self.i >= len(self.lens):
            lens: list[int] = []
            while not lens:
                lens = session_lengths(rng, self.dv)
            self._start(lens)
        n = self.lens[self.i]
        if self.i > 0 and not self.warm_pending and rng.random() < self.p_div and len(self.hist) > 4096:
            self.hist = self.hist[: int(len(self.hist) * rng.uniform(*DIVERGE_KEEP))]
        if n > len(self.hist):
            self.hist.extend(rng.randrange(100, 150_000) for _ in range(n - len(self.hist)))
        else:
            del self.hist[n:]
        warm = self.warm_pending
        self.warm_pending = False
        out = 1 if warm else max(1, int(quantile(OUT_KNOTS, rng.random())))
        think = 0.0 if (warm or self.i == 0) else min(THINK_CAP_S, quantile(THINK_KNOTS, rng.random(), log=False))
        self.i += 1
        return list(self.hist), out, think, warm


def run_agentx_uc_window(
    prof: S.Profile,
    cost_model: StepCostModel,
    *,
    seed: int = 42,
    lanes: int | None = None,
    window_s: float = WINDOW_S,
    grace_s: float = GRACE_S,
    mtp_k: int | None = None,
    mtp_al: float | None = None,
    xmove: bool = False,
    max_steps: int = 3_000_000,
) -> dict[str, Any]:
    """Replay `lanes` (default: the profile's bench_concurrency) agentx-uc lanes through the real schedulers on a
    virtual clock and return the harness window's throughput per chip (and its running value at every 300 s mark),
    realized lengths, TTFT, TPOT / interactivity and the window's per-component busy time."""
    lanes = lanes or prof.concurrency or LANES
    runner = Glm5SimRunner(prof, cost_model=cost_model, mtp_k=mtp_k, mtp_al=mtp_al, xmove=xmove)
    meta: dict[int, dict[str, Any]] = {}
    ready: list[tuple[float, int, list[int], int, int, AgentxUcLane]] = []
    rid = 0

    def make(lane: AgentxUcLane, t: float) -> None:
        nonlocal rid
        rid += 1
        ids, out, think, warm = lane.next()
        meta[rid] = {"len": len(ids), "warm": warm, "lane": lane}
        ready.append((t + think, rid, ids, out, lane.session_id, lane))

    all_lanes = [AgentxUcLane(seed, i) for i in range(lanes)]
    for ln in all_lanes:
        make(ln, 0.0)
    warm_left, deferred = lanes, []
    t_w: float | None = None
    at_w: dict[str, Any] = {}
    sent: dict[int, float] = {}
    steps = 0
    while steps < max_steps:
        active = [r for r in runner.replicas if not r.sched.idle()]
        t_step = min((r.clock.now_s for r in active), default=float("inf"))
        ready.sort(key=lambda e: (e[0], e[1]))
        if ready and not active:  # nothing in flight: the replay clock jumps past the system idle cap
            skip = ready[0][0] - max(r.clock.now_s for r in runner.replicas) - SYSTEM_IDLE_CAP_S
            if skip > 0:
                ready = [(e[0] - skip, *e[1:]) for e in ready]
        t_arr = ready[0][0] if ready else float("inf")
        if t_w is not None and min(t_step, t_arr) > t_w + window_s + grace_s:
            break
        if t_step == float("inf") and t_arr == float("inf"):
            break
        if ready and t_arr <= t_step + 1e-12:
            t, r_id, ids, out, session, _lane = ready.pop(0)
            if t_w is not None and t > t_w + window_s:
                continue  # the harness sends nothing after the window
            runner.submit(r_id, ids, out, arrive_s=t, safe=max(0, len(ids) - 64), session_id=session)
            sent[r_id] = t
            continue
        rep = min(active, key=lambda r: (r.clock.now_s, r.replica_id))
        for r_id in runner.step_replica(rep):
            m = meta[r_id]
            if not m["warm"]:
                make(m["lane"], rep.clock.now_s)
                continue
            warm_left -= 1
            deferred.append(m["lane"])
            if warm_left == 0:  # the window opens when every lane's warm-up turn is done
                t_w = max(r.clock.now_s for r in runner.replicas)
                at_w = {"breakdown_s": dict(runner.breakdown_s), "prefill_steps": runner.prefill_steps,
                        "verify_steps": runner.verify_steps + runner.decode_steps,
                        "by_groups": list(runner.packing_stats()["prefill_steps_by_groups"])}
                for ln in deferred:
                    make(ln, t_w)
                deferred.clear()
        steps += 1

    in_flight = runner.in_flight()
    ins: list[int] = []
    outs: list[int] = []
    ttfts: list[float] = []
    tpots: list[float] = []
    done: list[tuple[float, int, float | None]] = []  # (finish time in the window, prompt + output tokens, TPOT ms)
    t_last = (t_w or 0.0) + window_s
    for r_id, t0 in sent.items():
        if t_w is None or meta[r_id]["warm"] or t0 < t_w or r_id in in_flight:
            continue
        rec = runner.request_record(r_id)
        if rec["last_token_s"] is None or rec["last_token_s"] > t_w + window_s + grace_s:
            continue
        ins.append(meta[r_id]["len"])
        outs.append(rec["output_tokens"])
        ttfts.append((rec["first_token_s"] - t0) * 1e3)
        tpot = None
        if rec["output_tokens"] > 1:
            tpot = (rec["last_token_s"] - rec["first_token_s"]) * 1e3 / (rec["output_tokens"] - 1)
            tpots.append(tpot)
        done.append((rec["last_token_s"] - t_w, meta[r_id]["len"] + rec["output_tokens"], tpot))
        t_last = max(t_last, rec["last_token_s"])
    duration = (min(t_last, t_w + window_s + grace_s) - t_w) if t_w is not None else 0.0
    tokens = sum(ins) + sum(outs)
    marks = [CHECKPOINT_S * (i + 1) for i in range(int(window_s // CHECKPOINT_S))]
    checkpoints = []
    for c in marks:
        by_c = [d for d in done if d[0] <= c]
        p90 = _percentile([d[2] for d in by_c if d[2] is not None], 90.0)
        checkpoints.append({"t_s": c, "requests": len(by_c), "tput_per_chip": sum(d[1] for d in by_c) / c / runner.chips,
                            "p90_intvty": 1000.0 / p90 if p90 else 0.0})
    tpot50, tpot90 = _percentile(tpots, 50.0), _percentile(tpots, 90.0)
    bd = {k: v - at_w.get("breakdown_s", {}).get(k, 0.0) for k, v in runner.breakdown_s.items()}
    busy = sum(bd.values())
    by_groups = runner.packing_stats()["prefill_steps_by_groups"]
    stats = runner.scheduler_stats()
    return {
        "seed": seed,
        "cost_model": runner.cost_model.name,
        "chips": runner.chips,
        "window_start_s": t_w,
        "duration_s": duration,
        "requests": len(ins),
        "input_tokens": sum(ins),
        "output_tokens": sum(outs),
        "tput_per_chip": tokens / duration / runner.chips if ins and duration > 0 else 0.0,
        "isl_p50": _percentile(ins, 50.0),
        "isl_p90": _percentile(ins, 90.0),
        "isl_gt_524k": sum(x > 524288 for x in ins) / len(ins) if ins else 0.0,
        "osl_p50": _percentile(outs, 50.0),
        "ttft_ms_p50": _percentile(ttfts, 50.0),
        "ttft_ms_p90": _percentile(ttfts, 90.0),
        "tpot_ms_p50": tpot50,
        "tpot_ms_p90": tpot90,
        "median_intvty": 1000.0 / tpot50 if tpot50 else 0.0,
        "p90_intvty": 1000.0 / tpot90 if tpot90 else 0.0,
        "lanes": lanes,
        "checkpoints": checkpoints,
        "prefill_steps": runner.prefill_steps - at_w.get("prefill_steps", 0),
        "verify_steps": runner.verify_steps + runner.decode_steps - at_w.get("verify_steps", 0),
        "prefill_steps_by_groups": [a - b for a, b in zip(by_groups, at_w.get("by_groups", [0] * len(by_groups)))],
        "prefill_steps_by_groups_run": by_groups,
        "breakdown_s": bd,
        "breakdown_pct": {k: 100.0 * v / busy for k, v in sorted(bd.items(), key=lambda kv: -kv[1]) if v > 0}
        if busy > 0 else {},
        "cache_hits": stats["cache_hits"],
        "host_tier_hits": stats["host_tier_hits"],
        "spec_al": stats["spec_al"],
    }
