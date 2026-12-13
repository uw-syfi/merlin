"""The InferenceX 8k1k measure on the GLM-5.3-Flash replay: the client's workload and accounting, and in-service step
tables fitted to measured runs (calibration-8k1k-001).

A `glm-8k1k-c<N>` headline is one InferenceX client run (`.vibesys/evaluators/glm5-flash/inferencex_bench.py`): vLLM's
`benchmark_serving` with `--dataset-name random --random-input-len 8192 --random-output-len 1024 --random-range-ratio
0.8 --num-prompts 10C --max-concurrency C --request-rate inf --ignore-eos --num-warmups 2C` against a fresh service.
The replay reproduces it as follows:

- **Requests.** The dataset is numpy's legacy generator seeded 0: `np.random.seed(0)`, then 10C input lengths from
  `randint(6553, 8193)` and 10C output lengths from `randint(819, 1025)`. `infx_lens` rebuilds them in pure Python
  (MT19937 and numpy's masked rejection). Every measured run of a concurrency has exactly these lengths (input sums
  73,973 at C1 .. 9,454,961 at C128), so the replay serves the measured requests, not a resample.
- **Closed loop.** 10C requests share one semaphore of C slots and are issued in order: a finished request's slot goes
  to the next request in the list, not to a fixed lane. Before them come 2C warm-up copies of request 0 at the same
  concurrency. The timed run starts when the last warm-up request finishes.
- **Frontend.** A replica empties one pipelined iteration after its last token: the iteration launched before that
  token was read runs with the finished row as a zombie. The next request reaches the replica `frontend_ms +
  frontend_ms_per_conc x C` after that. The rank logs' "wave release: N adds (full) X ms after the replica emptied"
  read X = 33 (C1), 30 (C8), 42 (C32), 46-53 (C64) and 67-79 ms (C128). The replay therefore delivers a request one
  iteration plus X after the token that freed its slot. The frontend routes it to the replica with the fewest
  registered requests, ties to the lower index (`frontend.submit`). A request finishing later still counts, even if
  the replay has already stepped past it.
- **Headline.** `tput_per_chip` = (input + output tokens of the 10C requests) / (last token - start) / 16 chips.
  TPOT = (last token - first token) / (output tokens - 1) per request, and `median_intvty` = 1000 / median TPOT.

The cost side is the service's own step timer (`worker.StepTimer`: launch to ids, or a pipelined iteration's period),
so a preset (`InfxSteps`) is a measured in-service step table:

- the prefill step at its (T, C) shape with every DP group busy;
- one decode / spec iteration per (kind, k, row bucket B, context bucket) with all B rows of the bucket live;
- a credit per dead row of the bucket, per DP group. A wave's requests finish at their own output lengths, so its
  last ~15% of iterations run part-empty, and C8 / C16 never fill their bucket. Fitted across concurrencies: k=1 B8
  is 31.3 / 28.9 / 27.7 ms at 0.3 / 4.2 / 6.1 dead rows (C32 / C16 / C8), about 0.6 ms a row. The credit holds
  for DP groups that are loaded alike. It does not hold for one request in one group (C1 on the 32-rank layout): a
  k=1 B16 iteration of one request measures 30.6 ms, and the credit prices it at 27.2. Such presets carry their own
  rows with no credit (`c1_l64`, `c1_dp32_k1`, `c1_dp32_k3`, `c1_dp32_k3_solo`, `c1_dp32_k3_solo_j22`,
  `c1_dp32_k3_solo_hw`);
- the host time before each prefill step, which falls outside the timer. It is 0 in every preset: the calibration
  runs' durations, -0.7% to +0.7% off without it, leave no room to fit it.

A preset prices the serving code of its runs, including the module switches that no Profile field shows. The C64
k=1 runs served the fp32 pooled-key DSA front (`dsa.PK_BF16` False), but main serves the bf16 front. The C64
expectation therefore uses `c64_k1_bf16`, which shifts the fitted table by `PK_BF16_VS_FP32_MS`.

`fit_steps` solves the full-row table so that the replay's per-context means equal a measured run's
(`final_state.replicas[].decode_ms_by_ctx`). `PRESETS` are the tables fitted to the campaign runs of each served
configuration (`~/glm5-trn2` store, glm-8k1k-* tasks, with provenance per preset). `EXPECTATIONS` maps each final 8k1k
measure to its preset. `tests/test_glm5_sim_infx_8k1k.py` reproduces the calibration and held-out runs (`MEASURED`).
Run `replay.py --trace infx-8k1k --infx-task glm-8k1k-c<N>` (or `--infx-preset <name>` with `--profile`),
`run_infx_8k1k`, `reproduce` or `expectation`.
"""

from __future__ import annotations

import heapq
import random
import statistics
from dataclasses import dataclass, field, replace
from typing import Any

from merlin.serving.glm5_flash.service import settings as S
from merlin.sim.schema import StepCost, StepSummary

from .sim_runner import Glm5SimRunner

CHIPS = 16
ISL, OSL, RANGE_RATIO = 8192, 1024, 0.8
INFX_SEED = 0
PROMPTS_PER_CONC = 10
WARMUPS_PER_CONC = 2


# ── The InferenceX random dataset (numpy legacy RandomState, seed 0) ─────────────────────────────────────────────────
def _mt19937(seed: int) -> random.Random:
    """A `random.Random` whose `getrandbits(32)` draws are MT19937's `genrand_int32` after `init_genrand(seed)`, which
    is numpy's legacy `np.random.seed(int)`. Python's own `seed()` uses `init_by_array` instead."""
    mt = [seed & 0xFFFFFFFF]
    for i in range(1, 624):
        mt.append((1812433253 * (mt[-1] ^ (mt[-1] >> 30)) + i) & 0xFFFFFFFF)
    rng = random.Random()
    rng.setstate((3, tuple(mt) + (624,), None))
    return rng


def _randint(rng: random.Random, low: int, high: int, n: int) -> list[int]:
    """numpy legacy `RandomState.randint(low, high, size=n)` (int64): masked rejection on 32-bit draws."""
    span = high - 1 - low
    mask = (1 << span.bit_length()) - 1
    out = []
    for _ in range(n):
        v = rng.getrandbits(32) & mask
        while v > span:
            v = rng.getrandbits(32) & mask
        out.append(low + v)
    return out


def infx_lens(conc: int, *, prompts: int | None = None, seed: int = INFX_SEED) -> tuple[list[int], list[int]]:
    """The input and output lengths of the InferenceX 8k1k run at concurrency `conc` (10C prompts), in issue order."""
    n = PROMPTS_PER_CONC * conc if prompts is None else prompts
    rng = _mt19937(seed)
    ins = _randint(rng, int(ISL * RANGE_RATIO), ISL + 1, n)
    outs = _randint(rng, int(OSL * RANGE_RATIO), OSL + 1, n)
    return ins, outs


# ── In-service step table ─────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class InfxSteps:
    """The in-service step times of one served 8k1k configuration, in ms, as `worker.StepTimer` measures them."""

    name: str
    source: str = ""  # the measured runs (store, task, job, commit) the table is fitted to
    prefill_ms: tuple = ()  # ((T, C, ms), ...): one prefill step, every DP group busy
    # ((kind, k, B, C, ms), ...): one pipelined iteration, "decode" (k 0) or "spec" (k drafts), with all B rows of the
    # bucket live, at context bucket C (0: any). A bucket missing from the table is priced from the next larger one.
    # B "<B>s" (glm-8k1k-c1 plan 2): bucket B's solo form (the service's `spec_rows_hist` key: a verify with only block
    # 0 live in every DP group, `Profile.spec_solo`); a solo step of a bucket without such rows is priced from B's.
    iter_ms: tuple = ()
    row_credit_ms: float = 0.6  # per dead row of the bucket, per DP group (mean over the replica's groups)
    idle_group_credit_ms: float = 0.0  # per idle DP group of a prefill step
    prefill_gap_ms: float = 0.0  # host time before each prefill step (outside the step timer)
    # a finished request's replacement reaches its replica this long after the replica emptied (client + frontend)
    frontend_ms: float = 30.0
    frontend_ms_per_conc: float = 0.3
    chips: int = CHIPS

    def with_overrides(self, overrides: dict[str, Any]) -> "InfxSteps":
        kw: dict[str, Any] = {}
        for k, v in overrides.items():
            if k not in self.__dataclass_fields__:
                raise KeyError(f"Unknown InfxSteps field {k!r}; valid: {sorted(self.__dataclass_fields__)}")
            cur = getattr(self, k)
            kw[k] = type(cur)(v) if isinstance(cur, (int, float)) and not isinstance(cur, bool) else v
        return replace(self, **kw)

    def shifted(self, kind: str, k: int, b: int, delta_ms: float, *, name: str, source: str) -> "InfxSteps":
        """The table with every (kind, k, B) row moved by `delta_ms`: a measured per-step change, such as a kernel
        swap measured on the device."""
        rows = tuple((kd, kk, bb, c, ms + delta_ms if (kd, kk, bb) == (kind, k, b) else ms)
                     for kd, kk, bb, c, ms in self.iter_ms)
        return replace(self, name=name, source=source, iter_ms=rows)


def _bucket_key(b: int | str) -> int | str:
    """An `InfxSteps.iter_ms` row bucket: B (int), or "<B>s" for B's solo form."""
    if isinstance(b, str) and b.endswith("s"):
        return f"{int(b[:-1])}s"
    return int(b)


def _row_order(key: tuple) -> tuple:
    """(kind, k, B, C) rows in table order: B's rows, then its solo form's."""
    kind, k, b, c = key
    return kind, k, int(str(b).rstrip("s")), isinstance(b, str), c


class InfxCostModel:
    """A `merlin.sim.StepCostModel` that prices the replay's steps from an `InfxSteps` table. `tally` keeps, per
    (kind, k, priced bucket, context bucket), the steps, their dead rows and their ms (for `fit_steps`)."""

    def __init__(self, steps: InfxSteps, *, dp: int = 4) -> None:
        self.steps = steps
        self.dp = dp
        self.cfg = steps  # Glm5SimRunner reads cfg.chips
        self._prefill = {(int(t), int(c)): float(ms) for t, c, ms in steps.prefill_ms}
        self._iter: dict[tuple[str, int, int | str], dict[int, float]] = {}
        for kind, k, b, c, ms in steps.iter_ms:
            self._iter.setdefault((str(kind), int(k), _bucket_key(b)), {})[int(c)] = float(ms)
        self.tally: dict[tuple[str, int, int | str, int], list[float]] = {}

    @property
    def name(self) -> str:
        return self.steps.name

    def prefill_step_ms(self, t: int, c: int) -> float:
        ms = self._prefill.get((t, c))
        if ms is not None:
            return ms
        rows = sorted((cc, v) for (tt, cc), v in self._prefill.items() if tt == t)
        if not rows:
            raise KeyError(f"{self.steps.name}: no prefill row with T={t} (rows: {sorted(self._prefill)})")
        above = [v for cc, v in rows if cc >= c]
        return above[0] if above else rows[-1][1]

    def bucket(self, kind: str, k: int, b: int) -> int:
        """The table's row bucket that prices bucket `b`: `b` itself, else the next larger one, else the largest."""
        have = sorted(bb for kd, kk, bb in self._iter if (kd, kk) == (kind, k) and isinstance(bb, int))
        if not have:
            raise KeyError(f"{self.steps.name}: no {kind} iteration with k={k} (rows: {sorted(self._iter)})")
        return b if b in have else next((bb for bb in have if bb > b), have[-1])

    def full_ms(self, kind: str, k: int, b: int | str, c: int) -> float:
        by_c = self._iter[(kind, k, b)]
        if c in by_c:
            return by_c[c]
        above = sorted(cc for cc in by_c if cc >= c)
        return by_c[above[0]] if above else by_c[max(by_c)]

    def price_step(self, step: StepSummary) -> StepCost:
        s = self.steps
        extra = step.extra or {}
        if step.step_kind == "prefill":
            t, c = int(extra.get("shape_t") or step.prefill_chunk), int(extra.get("shape_c") or step.max_context)
            idle = max(0, self.dp - max(1, step.groups_busy))
            ms = self.prefill_step_ms(t, c) - s.idle_group_credit_ms * idle
            return StepCost(device_ms=ms, host_ms=s.prefill_gap_ms,
                            breakdown={"prefill": ms, "host_gap": s.prefill_gap_ms})
        kind = "spec" if step.step_kind == "verify" else "decode"
        k = int(step.draft_tokens) if kind == "spec" else 0
        b = self.bucket(kind, k, int(extra.get("shape_b") or 8))
        c = int(extra.get("shape_c") or step.max_context)
        dead = max(0.0, b - step.decode_rows / self.dp)  # dead rows per DP group (mean)
        if extra.get("solo") and (kind, k, f"{b}s") in self._iter:  # the solo form's own rows
            b = f"{b}s"
        ms = self.full_ms(kind, k, b, c) - s.row_credit_ms * dead
        t = self.tally.setdefault((kind, k, b, c), [0, 0.0, 0.0])
        t[0] += 1
        t[1] += dead
        t[2] += ms
        return StepCost(device_ms=ms, breakdown={"decode" if kind == "decode" else "verify": ms})


# ── The client run ────────────────────────────────────────────────────────────────────────────────────────────────────
class _InfxRunner(Glm5SimRunner):
    """`Glm5SimRunner` with the 8k1k frontend's routing (`frontend.submit`, no prefix cache): the replica with the
    fewest registered requests, ties to the lower index. A request counts until its finish time, including one the
    replay stepped past before this arrival."""

    route_t: float = 0.0
    pending: list[list[float]]

    def choose_replica(self, *, session_id: int | None = None):
        def load(r) -> int:
            return r.load + sum(1 for f in self.pending[r.replica_id] if f > self.route_t)
        return min(self.replicas, key=lambda r: (load(r), r.replica_id))


@dataclass
class _RepStats:
    """Per-replica counters in the measured service's terms (final_state.replicas[i])."""

    steps_prefill: int = 0
    steps_decode: int = 0  # decode steps or spec iterations
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    ctx_hist: dict[int, int] = field(default_factory=dict)
    ctx_ms: dict[int, float] = field(default_factory=dict)
    releases_s: list[float] = field(default_factory=list)

    def add(self, summary: StepSummary, total_ms: float) -> None:
        if summary.step_kind == "prefill":
            self.steps_prefill += 1
            self.prefill_ms += total_ms
            return
        self.steps_decode += 1
        self.decode_ms += total_ms
        c = int((summary.extra or {}).get("shape_c") or 0)
        self.ctx_hist[c] = self.ctx_hist.get(c, 0) + 1
        self.ctx_ms[c] = self.ctx_ms.get(c, 0.0) + total_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps_prefill": self.steps_prefill, "steps_decode": self.steps_decode,
            "prefill_step_ms_mean": round(self.prefill_ms / self.steps_prefill, 2) if self.steps_prefill else None,
            "decode_step_ms_mean": round(self.decode_ms / self.steps_decode, 2) if self.steps_decode else None,
            "decode_ctx_hist": {str(c): n for c, n in sorted(self.ctx_hist.items())},
            "decode_ms_by_ctx": {str(c): round(self.ctx_ms[c] / n, 2) for c, n in sorted(self.ctx_hist.items())},
        }


def _pct(xs: list[float], p: float) -> float:
    ys = sorted(xs)
    k = (len(ys) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(ys) - 1)
    return ys[lo] + (k - lo) * (ys[hi] - ys[lo])


def infx_profile(profile: str, overrides: dict[str, Any] | None = None):
    from .replay import _apply_profile_overrides  # (replay imports this module)

    prof = S.PROFILES[profile]
    return _apply_profile_overrides(prof, overrides) if overrides else prof


def run_infx_8k1k(
    profile: str,
    steps: InfxSteps,
    *,
    conc: int | None = None,
    profile_overrides: dict[str, Any] | None = None,
    mtp_k: int | None = None,
    mtp_al: float | None = None,
    warmup: bool = True,
    prompts: int | None = None,
    cost_model: InfxCostModel | None = None,
) -> dict[str, Any]:
    """Run one InferenceX 8k1k client against a fresh service of `profile`, priced by `steps`. Return the headline
    and the measured run's components: duration, requests, TTFT / TPOT / E2EL, AL, and per replica the step counts
    and means, the waves and their release times."""
    prof = infx_profile(profile, profile_overrides)
    conc = int(conc or prof.concurrency)
    eff_k = prof.mtp_k if mtp_k is None else int(mtp_k)
    dp = S.engine_config(prof=prof).dp
    cm = cost_model or InfxCostModel(steps, dp=dp)
    runner = _InfxRunner(prof, cost_model=cm, mtp_k=eff_k, mtp_al=mtp_al)
    runner.pending = [[] for _ in runner.replicas]
    ins, outs = infx_lens(conc, prompts=prompts)
    gap_s = (steps.frontend_ms + steps.frontend_ms_per_conc * conc) / 1e3

    n_warm = WARMUPS_PER_CONC * conc if warmup else 0
    reqs = [(ins[0], outs[0])] * n_warm + list(zip(ins, outs))  # rid = index + 1
    stats = [_RepStats() for _ in runner.replicas]
    release = Glm5SimRunner._maybe_release_wave

    def logged_release(self, r, now_s, *, force=False):
        ok = release(self, r, now_s, force=force)
        if ok:
            stats[r.replica_id].releases_s.append(r.clock.now_s)
        return ok

    runner._maybe_release_wave = logged_release.__get__(runner)

    arrivals: list[tuple[float, int]] = []
    sent_s: dict[int, float] = {}
    nxt, inflight, t0 = 0, 0, 0.0
    phase_end = n_warm if n_warm else len(reqs)
    waves0 = [0] * len(runner.replicas)

    def issue(t: float, zombie_s: float = 0.0) -> None:
        nonlocal nxt, inflight
        while inflight < conc and nxt < phase_end:
            sent_s[nxt + 1] = t
            heapq.heappush(arrivals, (t + zombie_s + gap_s, nxt + 1))
            nxt += 1
            inflight += 1

    issue(0.0)
    while True:
        active = [r for r in runner.replicas if not r.sched.idle()]
        t_step = min((r.clock.now_s for r in active), default=float("inf"))
        waves = [(t, r) for r in runner.replicas if (t := runner.next_wave_release_s(r)) is not None]
        t_wave = min((t for t, _ in waves), default=float("inf"))
        t_arr = arrivals[0][0] if arrivals else float("inf")
        if min(t_step, t_wave, t_arr) == float("inf"):
            if nxt < len(reqs) and inflight == 0:  # the warm-up is over: the timed run starts
                t0 = max(r.clock.now_s for r in runner.replicas)
                for r in runner.replicas:
                    r.clock.advance_to(t0)
                waves0 = [r.sched.stats.waves for r in runner.replicas]
                phase_end = len(reqs)
                issue(t0)
                continue
            break
        if t_arr <= min(t_step, t_wave) + 1e-12:
            t, rid = heapq.heappop(arrivals)
            runner.route_t = t
            isl, osl = reqs[rid - 1]
            runner.submit(rid, [100] * isl, osl, arrive_s=t)
            continue
        if t_wave <= t_step + 1e-12:
            for t, r in waves:
                if t <= t_wave + 1e-12:
                    runner._maybe_release_wave(r, now_s=t, force=True)
            continue
        rep = min(active, key=lambda r: (r.clock.now_s, r.replica_id))
        done = runner.step_replica(rep)
        step_ms = runner.last_cost.total_ms if runner.last_cost is not None else 0.0
        if runner.last_summary is not None:
            stats[rep.replica_id].add(runner.last_summary, step_ms)
        now = rep.clock.now_s
        if done:
            pend = runner.pending[rep.replica_id]
            pend[:] = [f for f in pend if f > runner.route_t] + [now] * len(done)
            inflight -= len(done)
            issue(now, step_ms / 1e3)  # (the zombie iteration: about one more step like this one)

    timed = range(n_warm + 1, len(reqs) + 1)
    recs = {rid: runner.request_record(rid) for rid in timed}
    duration = max(rec["last_token_s"] for rec in recs.values()) - t0
    tokens_in = sum(reqs[rid - 1][0] for rid in timed)
    tokens_out = sum(rec["output_tokens"] for rec in recs.values())
    tpots, ttfts, e2es = [], [], []
    for rid, rec in recs.items():
        ttfts.append((rec["first_token_s"] - sent_s[rid]) * 1e3)
        e2es.append((rec["last_token_s"] - sent_s[rid]) * 1e3)
        if rec["output_tokens"] > 1:
            tpots.append((rec["last_token_s"] - rec["first_token_s"]) * 1e3 / (rec["output_tokens"] - 1))
    tpot = statistics.median(tpots)
    sched = [r.sched.stats for r in runner.replicas]
    verify = sum(s.spec_verify_steps for s in sched)
    committed = sum(s.spec_committed_tokens for s in sched)
    first_release = min((st.releases_s[0] for st in stats if st.releases_s), default=0.0)
    return {
        "profile": prof.name, "steps": steps.name, "conc": conc, "mtp_k": eff_k,
        "completed": len(recs), "duration_s": duration,
        "total_input_tokens": tokens_in, "total_output_tokens": tokens_out,
        "tput_per_chip": (tokens_in + tokens_out) / duration / steps.chips,
        "median_tpot_ms": tpot, "median_intvty": 1000.0 / tpot, "p90_tpot_ms": _pct(tpots, 90),
        "median_ttft_ms": statistics.median(ttfts), "mean_ttft_ms": statistics.fmean(ttfts),
        "p90_ttft_ms": _pct(ttfts, 90), "median_e2el_ms": statistics.median(e2es),
        "measured_al": round(committed / verify, 4) if verify else None,
        "waves_timed": [s.waves - w for s, w in zip(sched, waves0)],
        "warmup_s": t0 - first_release,
        "replicas": [{**st.to_dict(), "waves": s.waves, "finished": s.finished,
                      "wave_release_s": [round(t - first_release, 2) for t in st.releases_s]}
                     for st, s in zip(stats, sched)],
    }


# ── Fitting a table to a measured run ─────────────────────────────────────────────────────────────────────────────────
def measured_step_means(final_state: dict[str, Any]) -> tuple[dict[int, tuple[int, float]], float]:
    """A measured run's in-service iteration means by context bucket ({C: (iterations, mean ms)}, over its replicas)
    and its prefill step mean, from the evaluator's `final_state`."""
    reps = [r for r in final_state["replicas"] if r.get("decode_step_ms_mean") is not None]
    by_ctx: dict[int, list[float]] = {}
    for rep in reps:
        for c, n in rep["decode_ctx_hist"].items():
            a = by_ctx.setdefault(int(c), [0, 0.0])
            a[0] += n
            a[1] += n * rep["decode_ms_by_ctx"][c]
    n_pre = sum(r["steps_prefill"] for r in reps)
    pre = sum(r["prefill_step_ms_mean"] * r["steps_prefill"] for r in reps) / n_pre
    return {c: (int(n), s / n) for c, (n, s) in sorted(by_ctx.items())}, pre


def fit_steps(
    profile: str,
    base: InfxSteps,
    final_state: dict[str, Any],
    *,
    fit: tuple[str, int, int],
    profile_overrides: dict[str, Any] | None = None,
    mtp_k: int | None = None,
    rounds: int = 3,
    name: str | None = None,
    source: str = "",
) -> InfxSteps:
    """Fit `base` to a measured run. Every prefill row becomes the measured prefill mean, and the full-row ms of
    bucket `fit` = (kind, k, B) at each context bucket is set so that the replay's mean iteration in that context
    bucket equals the measured one. Rows of other buckets and the credits are kept."""
    meas, pre = measured_step_means(final_state)
    kind, k, b = fit
    steps = replace(base, name=name or base.name, source=source or base.source,
                    prefill_ms=tuple((t, c, round(pre, 2)) for t, c, _ in base.prefill_ms))
    dp = S.engine_config(prof=infx_profile(profile, profile_overrides)).dp
    for _ in range(rounds):
        cm = InfxCostModel(steps, dp=dp)
        run_infx_8k1k(profile, steps, profile_overrides=profile_overrides, mtp_k=mtp_k, cost_model=cm)
        rows = {(kd, kk, bb, c): ms for kd, kk, bb, c, ms in steps.iter_ms}
        for c, (_n, ms_meas) in meas.items():
            mine = cm.tally.get((kind, k, b, c))
            if not mine:
                continue
            others = [v for key, v in cm.tally.items() if key[3] == c and key[:3] != (kind, k, b)]
            n_all = mine[0] + sum(v[0] for v in others)
            # the bucket's mean that, with the other buckets' priced steps, gives the measured mean at this context
            target = (ms_meas * n_all - sum(v[2] for v in others)) / mine[0]
            rows[(kind, k, b, c)] = round(target + steps.row_credit_ms * mine[1] / mine[0], 3)
        if any(key[:3] == (kind, k, b) and key[3] != 0 for key in rows):
            rows.pop((kind, k, b, 0), None)
        order = sorted(rows, key=_row_order)
        steps = replace(steps, iter_ms=tuple((*key, rows[key]) for key in order))
    return steps


# ── Presets: in-service tables fitted to the campaign's measured runs (calibration-8k1k-001) ─────────────────────────
_STORE = "~/glm5-trn2 .vibesys-state"
_PF8 = ((8192, 8192), (8192, 9216))  # 8192-token chunk: every prompt (<= 8192 tokens) is one chunk at context 8192
_PF4 = ((4096, 4096), (4096, 8192), (4096, 9216))  # 4096-token chunk: two steps a prompt


def _pf(shapes: tuple, ms: float) -> tuple:
    return tuple((t, c, ms) for t, c in shapes)


def _rows(kind: str, k: int, b: int | str, by_ctx: dict[int, float]) -> tuple:
    return tuple((kind, k, b, c, ms) for c, ms in sorted(by_ctx.items()))


_C64_K1_B16 = _rows("spec", 1, 16, {7680: 37.535, 8704: 39.366, 9216: 40.151})

# C128 block-scaled vs per-channel experts at 32 rows per group, pipelined periods on device:
# glm-8k1k-i15-gpu-mtp j13 (69b8641e), two replicas, both orders.
#   decode_32x8704 64.704 vs 55.821 ms; draft_32x8704 3.988 vs 3.833 ms.
#   At 16 rows the two agree: decode 38.649 vs 38.455, draft 3.383 vs 3.498.
C128_BLOCK_VS_CHANNEL_MS = round((64.704 - 55.821) + (3.988 - 3.833), 2)  # 9.04 ms per k=1 B32 iteration

# The bf16 pooled-key DSA decode front (`dsa.PK_BF16` True, served on main) vs the fp32 front, per k=1 B16 iteration.
# The C64 k=1 runs (615848aa, 0e263765; c64-mtp plan 1) served the fp32 front. Their self-test probe lines put torch's
# scores at the fp32 q_idx reference; merlin's put them at the bf16 reference. The C32 / C8 / C16 / C128 runs served
# the bf16 front, as main does.
#   one request, pipelined p50 (protected checks): merlin glm-8k1k-c64 j5 / c8 j4 (80c85c26) 30.65 / 30.55 ms and
#     campaign i15-gpu-mtp j20 (b023585e) 30.65 ms, vs campaign c64-mtp j4 (0e263765) / c64-mtp-r1 j1 (615848aa)
#     31.55 ms: -0.95 ms;
#   16 rows, the warm-up's pipelined pair / 2: measure b023585e j21 79.26 ms (per-channel experts, +0.08 ms vs block
#     at 16 rows, j13) vs measures 615848aa j2 / 0e263765 j5 81.35 ms: -0.97 ms. Merlin checks 78.59 vs campaign
#     checks 82.16 ms: -1.79 ms;
#   the front kernel alone (campaign 86580919, j17): 11 layers x (122.4 - 165.0) us: -0.47 ms.
# Refitting C128's B32 rows with bf16 B16 tail rows moves main's C128 replay by -0.06%, so c128_k1_channel keeps the
# fitted table.
PK_BF16_VS_FP32_MS = -1.0

# C1 on main's two 32-rank replicas (the l64 stack unmerged). The frontend sends every request to replica 0 (ties go to
# the lower index, as in campaign C1 j2), and one request sits alone in group 0 of the replica's lockstep block.
# k=1 B16 (main's C1 before glm-8k1k-c1 plan 1): each iteration carries one request's 2 verify rows in the 16-row block.
# The table is fitted to merlin glm-8k1k-c1 j15 (96e5dd0): 30.21 / 30.33 / 30.25 ms at context 7680 / 8704 / 9216 (flat,
# as one-request iterations are in both measured C1 layouts: j2 24.11-24.29, l64 j49 9.82-9.96 ms), and 1007.2 ms for
# the prefill step with one busy DP group of an 8192-token chunk. Before j15 the table was assembled from measured
# pieces (the one-request waves of merlin's k=1 B16 checks, 30.65 / 30.55 ms p50 at 80c85c26, plus 0.12 ms for the
# live rows' 512 pools; the tkg2 checks' 922 ms one-group prefill plus real prompts' attention: 1050 ms), which
# priced j15 at -1.7%.
C1_DP32_ITER_MS = {7680: 30.21, 8704: 30.33, 9216: 30.25}
C1_DP32_PREFILL_MS = 1007.2

# k=3 B8 (glm-8k1k-c1 plan 1: C1 on C8's MTP settings): one request's 4 verify rows in the 8-row block. Plan 1 alone
# has no full run (j30 measures plans 1 + 2 + 5: c1_dp32_k3_solo_hw, below), so these rows are its prediction: the
# j15-fitted k=1 B16 rows plus the one-request iteration's k=3 B8 - k=1 B16 delta in the protected checks
# (final_state replica 0, pipelined p50 at context bucket 7680, prompts of tens of tokens):
# - k=1 B16: merlin glm-8k1k-c64 j5 30.65, c8 j4 30.55 (80c85c26), c1 j15's check 30.55 (96e5dd0): mean 30.583 ms;
# - k=3 B8: merlin glm-8k1k-c8 j6 29.95, c16 j3 29.85 (814d1388), c8 j9's check 30.05 (96e5dd0); campaign c8-mtp-r1 j4
#   29.95 (4b2aa1c2), c16-mtp-r1 j3 30.05 (5eb50b7b): mean 29.97 ms.
# Halving the block (streams, mHC, KDA, DSA, collectives) pays for the 2 extra chained drafts. The prefill shape and
# placement are k=1's, so the prefill row is j15's.
C1_K3_B8_VS_K1_B16_MS = round(29.97 - 30.583, 3)  # -0.613

# Its solo form (glm-8k1k-c1 plan 2, `Profile.spec_solo`; the service's "8s" rows): only block 0 is ever live at C1, so
# the 34 KDA chain sites run on its 4 rows, the stage-B quad + N chain at 114.5 us a layer against the ip_q quad's
# 147.6 us at 8 rows (kda.md issue 18, one LNC2 core, device; bitwise), -1.125 ms an iteration, and their zero-padded
# partials cost up to +0.1 ms (uc-c1 plan 4). The DSA sites keep all 8 rows (`engine._ar`). Plan 2's prediction: plans
# 1 + 2 in service follow (C1_SOLO_ITER_MS).
C1_SOLO_VS_FULL_MS = -1.1

# Plans 1 + 2 in service (ccdb3dd): the one-request solo iteration, replica 0, measures 28.95 ms p50 in glm-8k1k-c1
# j21's check and 29.01 / 28.97 / 29.02 ms means over three ~7700-token requests in j22's k=3 arm (8704 bucket), flat
# over contexts as one-request iterations are (j15): 0.4-0.5 ms above c1_dp32_k3_solo's 8s rows (28.50-28.62).
# c1_dp32_k3_solo_j22 carries the measured 29.0 ms as its 8s rows.
C1_SOLO_ITER_MS = 29.0
# Plan 5 (`Profile.head_world`, C1's solo form): the 4 vocab heads an iteration (verify + 3 drafts) world-sharded over
# the replica's 32 ranks, 0.389 -> 0.120 ms a call (device probe j25, one LNC2 core, the real lm_head; bitwise), less
# ~0.016 ms for the 4x larger gathers: 4 x 0.269 - 0.016 = 1.06 ms; the plan's central -1.03 on c1_dp32_k3_solo_j22
# (27.97 ms an iteration: 53.35 tok/s/chip), which priced j30 (below) at -2.5%. Its eh_proj split is not served (j26).
C1_HEAD_WORLD_MS = -1.03
# Plans 1 + 2 + 5 in service: merlin glm-8k1k-c1 j30 (eb898f7 = 455015c + task files), 3720 solo iterations on replica
# 0 (spec_rows_hist all "8s", AL 2.993): 27.30 / 27.19 / 26.79 ms at context 7680 / 8704 / 9216 (flat, as one-request
# iterations are), p50 27.25 ms, and 1006.1 ms for the prefill step. c1_dp32_k3_solo_hw carries these rows.
# The probe's prediction matches the checks (j21 28.95 -> j27 27.95 ms p50: -1.0 ms), but in service plan 5 saves
# ~1.8 ms (j22's probe arm 29.0 -> j30 27.19 ms at 8704): the run sits further below its check than before. The
# check-to-run offsets (the check's one-request p50, final_state replica 0: 47-68 iterations of short requests, all at
# context bucket 7680, against the run's in-run iteration over thousands of iterations of ~8k-token requests):
# - k=1 B16 (main before plan 1): j15's check 30.55, j15 30.25 ms p50: -0.3 ms;
# - plans 1 + 2: j21's check 28.95, j22's probe arm 29.0 ms (means over three ~7700-token requests): ~0;
# - plans 1 + 2 + 5: j27's check 27.95 (47 iterations; mean 28.59), j30 27.25 ms p50: -0.7 ms.
# The cause of the extra 0.7-0.8 ms in service is not isolated. It is measured, so the preset is fitted to j30 rather
# than built from the checks' delta.
C1_HW_ITER_MS = {7680: 27.3, 8704: 27.19, 9216: 26.79}
C1_HW_PREFILL_MS = 1006.1

# C16 on main (#115) serves the configuration of campaign c16-mtp-r1 j4 (5eb50b7b): MTP k=3, 2 requests x 4 verify
# rows in the 8-row bucket, block-scaled experts, the bf16 front, chunk 8192. The two commits have the same Profile,
# EngineConfig, warm-up shapes and wave capacity, and the same module switches on that path (dsa.PK_BF16, block scales,
# the tkg2 KDA prefill, the ip_q quad verify chain at B 8). The expectation therefore uses that run's own table,
# c16_k3, which replays j4 at -0.2%. The C8 table c8_k3 prices j4 at -1.7%.
# Merlin's k=3 B8 protected checks (814d1388) show the same one-request iterations as the campaign's (p50 29.85-29.95
# vs 29.95-30.05 ms). Their warm pipelined 8-row pairs read 0.9-1.4 ms longer (70.4-72.9 vs 69.1-70.9 ms), so the
# band's low side holds +0.7 ms an iteration (-1.8%).

PRESETS: dict[str, InfxSteps] = {
    # C64, MTP k=1, B16, block-scaled experts (merlin main C64)
    "c64_k1": InfxSteps(
        name="c64_k1", source=f"{_STORE} glm-8k1k-c64-mtp-r1 j2 (615848aa)",
        prefill_ms=_pf(_PF8, 1270.95), iter_ms=_C64_K1_B16),
    # C32, MTP k=3, B16 (merlin main C32)
    "c32_k3": InfxSteps(
        name="c32_k3", source=f"{_STORE} glm-8k1k-c32-mtp-r1 j8 (664c3cad)",
        prefill_ms=_pf(_PF8, 1252.9), iter_ms=_rows("spec", 3, 16, {7680: 40.464, 8704: 41.851, 9216: 42.552})),
    # C8, MTP k=3, B8 (PR #115: C8 / C16 on k=3)
    "c8_k3": InfxSteps(
        name="c8_k3", source=f"{_STORE} glm-8k1k-c8-mtp-r1 j5 (4b2aa1c2)",
        prefill_ms=_pf(_PF8, 1263.15), iter_ms=_rows("spec", 3, 8, {7680: 33.712, 8704: 34.184, 9216: 34.202})),
    # C16, MTP k=3, B8 (PR #115; merlin main C16)
    "c16_k3": InfxSteps(
        name="c16_k3", source=f"{_STORE} glm-8k1k-c16-mtp-r1 j4 (5eb50b7b)",
        prefill_ms=_pf(_PF8, 1256.75), iter_ms=_rows("spec", 3, 8, {7680: 32.772, 8704: 33.557, 9216: 33.672})),
    # MTP k=1, B8 (C32's k=1 arm; with the dead-row credit it also prices C16 / C8 k=1 B8)
    "c32_k1_b8": InfxSteps(
        name="c32_k1_b8", source=f"{_STORE} glm-8k1k-c32-mtp-r1 j2 (d4bf8fdb)",
        prefill_ms=_pf(_PF8, 1252.1), iter_ms=_rows("spec", 1, 8, {7680: 30.957, 8704: 31.498, 9216: 31.494})),
    # C128, no MTP, B16, block-scaled experts
    "c128_k0": InfxSteps(
        name="c128_k0", source=f"{_STORE} glm-8k1k-i15-gpu j31 (607f768b)",
        prefill_ms=_pf(_PF8, 1271.3),
        iter_ms=_rows("decode", 0, 16, {7680: 34.516, 8192: 35.486, 8704: 36.567, 9216: 36.404})),
    # C128, MTP k=1, B32, per-channel expert scales (merlin main C128). The B32 rows are fitted to the run, and
    # the tail's B16 rows are the C64 k=1 block-scaled rows (j13: the scales agree at 16 rows).
    "c128_k1_channel": InfxSteps(
        name="c128_k1_channel", source=f"{_STORE} glm-8k1k-i15-gpu-mtp j21 (b023585e); B16 rows: c64_k1",
        prefill_ms=_pf(_PF8, 1276.4),
        iter_ms=_rows("spec", 1, 32, {7680: 52.144, 8704: 53.412, 9216: 55.6}) + _C64_K1_B16),
    # C1 on the 64-rank latency layout (PRs #111/#112/#116/#119/#120, ported from campaign 00974375; served C1
    # 5f413543), no MTP. Every iteration has one live row, so the dead-row credit is 0.
    "c1_l64": InfxSteps(
        name="c1_l64", source=f"{_STORE} glm-8k1k-c1 j49 (5f413543)",
        prefill_ms=_pf(_PF4, 640.7), row_credit_ms=0.0,
        iter_ms=_rows("decode", 0, 8, {7168: 9.96, 7680: 9.84, 8192: 9.83, 8704: 9.87, 9216: 9.82})),
    # C1 on two 32-rank replicas, no MTP, decode B8 at 4096-token chunks: the pre-MTP campaign commit's in-service
    # table. It checks the layout's accounting (routing, one request at a time, TTFT), not main's step costs.
    "c1_dp32_j2": InfxSteps(
        name="c1_dp32_j2", source=f"{_STORE} glm-8k1k-c1 j2 (ab21b775)",
        prefill_ms=_pf(_PF4, 640.9), row_credit_ms=0.0,
        iter_ms=_rows("decode", 0, 8, {7168: 24.11, 7680: 24.29, 8192: 24.25, 8704: 24.29, 9216: 24.16})),
    # C1 before plan 1: two 32-rank replicas, MTP k=1, B16, one request per iteration (C1_DP32_ITER_MS / _PREFILL_MS)
    "c1_dp32_k1": InfxSteps(
        name="c1_dp32_k1", source="merlin glm-8k1k-c1 j15 (96e5dd0)",
        prefill_ms=_pf(_PF8, C1_DP32_PREFILL_MS), row_credit_ms=0.0,
        iter_ms=_rows("spec", 1, 16, C1_DP32_ITER_MS)),
    # C1 at glm-8k1k-c1 plan 1: MTP k=3, B8, one request per iteration (c1_dp32_k1 + C1_K3_B8_VS_K1_B16_MS)
    "c1_dp32_k3": InfxSteps(
        name="c1_dp32_k3",
        source="c1_dp32_k1 (merlin glm-8k1k-c1 j15, 96e5dd0) + the one-request checks' k=3 B8 - k=1 B16 (-0.613 ms)",
        prefill_ms=_pf(_PF8, C1_DP32_PREFILL_MS), row_credit_ms=0.0,
        iter_ms=_rows("spec", 3, 8, {c: round(ms + C1_K3_B8_VS_K1_B16_MS, 3) for c, ms in C1_DP32_ITER_MS.items()})),
}
# C128 with block-scaled experts (main before it served per-channel ones): MTP k=1, B32. Never measured as a full
# run: the per-channel table plus the measured block-scaled cost at 32 rows.
PRESETS["c128_k1_block"] = PRESETS["c128_k1_channel"].shifted(
    "spec", 1, 32, C128_BLOCK_VS_CHANNEL_MS, name="c128_k1_block",
    source="c128_k1_channel + glm-8k1k-i15-gpu-mtp j13 (69b8641e) block vs per-channel at 32 rows (+9.04 ms)")
# C64 on main: the fp32-front C64 table with the bf16 front (PK_BF16_VS_FP32_MS on every B16 row)
PRESETS["c64_k1_bf16"] = PRESETS["c64_k1"].shifted(
    "spec", 1, 16, PK_BF16_VS_FP32_MS, name="c64_k1_bf16",
    source="c64_k1 + the bf16 pooled-key front (-1.0 ms per k=1 B16 iteration)")
# C1 on main (glm-8k1k-c1 plans 1 + 2): c1_dp32_k3's B8 rows and their solo form, which every one-request iteration
# takes ("8s": the B8 rows + C1_SOLO_VS_FULL_MS)
PRESETS["c1_dp32_k3_solo"] = replace(
    PRESETS["c1_dp32_k3"], name="c1_dp32_k3_solo",
    source="c1_dp32_k3 + the solo form's 34 KDA sites at 4 rows (kda.md issue 18 chain kernels: -1.1 ms)",
    iter_ms=PRESETS["c1_dp32_k3"].iter_ms + tuple(("spec", 3, "8s", c, round(ms + C1_SOLO_VS_FULL_MS, 3))
                                                  for _, _, _, c, ms in PRESETS["c1_dp32_k3"].iter_ms))
# Plans 1 + 2 as measured (C1_SOLO_ITER_MS on every 8s row), and C1 on main (plans 1 + 2 + 5) fitted to j30
PRESETS["c1_dp32_k3_solo_j22"] = replace(
    PRESETS["c1_dp32_k3_solo"], name="c1_dp32_k3_solo_j22",
    source="c1_dp32_k3_solo with its 8s rows at the solo iteration plans 1 + 2 measure in service (glm-8k1k-c1 j21 "
           "28.95 ms p50, j22 29.0 ms mean, flat)",
    iter_ms=PRESETS["c1_dp32_k3"].iter_ms + tuple(("spec", 3, "8s", c, C1_SOLO_ITER_MS)
                                                  for _, _, _, c, _ in PRESETS["c1_dp32_k3"].iter_ms))
PRESETS["c1_dp32_k3_solo_hw"] = replace(
    PRESETS["c1_dp32_k3_solo"], name="c1_dp32_k3_solo_hw", source="merlin glm-8k1k-c1 j30 (eb898f7)",
    prefill_ms=_pf(_PF8, C1_HW_PREFILL_MS),
    iter_ms=PRESETS["c1_dp32_k3"].iter_ms + _rows("spec", 3, "8s", C1_HW_ITER_MS))

# The C1 configurations the runs served, as overrides of settings.PROFILES["C1"] (since glm-8k1k-c1 plan 4 the latency
# layout with MTP k = 3, which the sim does not price: sim_runner prices a latency-layout decode as the "dp" plain
# step). DP_C1: C1 on two 32-rank replicas (glm-8k1k-c1 plans 1 + 2 + 5: k = 3 in the 8-row bucket's solo form).
# L64_C1: the latency layout without MTP (campaign j49 / j44, glm-8k1k-c1-mtp j2), scheduled as one 64-rank "dp"
# replica, 4096-token chunks; its plain decode is priced from the c1_l64 rows.
DP_C1 = {"replicas": 2, "world": 32, "slots": 17, "chunk": 8192, "decode_layout": "dp", "decode_buckets": "8",
         "spec_rows": "8", "spec_solo": True, "mtp_k": 3}
L64_C1 = {"replicas": 1, "world": 64, "slots": 3, "mtp_k": 0, "chunk": 4096, "decode_layout": "dp",
          "decode_buckets": "8"}

# Measured runs (campaign store ~/glm5-trn2, InferenceX 8k1k, seed 0): the calibration runs of each preset, held-out
# runs of the same configuration, and cross runs (another concurrency, priced with the dead-row credit). Components
# from the evaluator's result: duration, requests, medians, and final_state over the replicas (iteration mean,
# iterations, prefill steps and mean, MTP acceptance length).
_R = ("task", "job", "commit", "profile", "overrides", "mtp_k", "preset", "role",
      "tput_per_chip", "duration_s", "completed", "median_tpot_ms", "median_ttft_ms",
      "iter_ms", "iterations", "prefill_steps", "prefill_ms", "al")
_B8 = {"spec_rows": "8"}
_B8K3 = {"spec_rows": "8", "mtp_k": 3}
_B16K1 = {**DP_C1, "spec_rows": "16", "mtp_k": 1, "spec_solo": False}  # C1 before glm-8k1k-c1 plans 1 / 2
MEASURED: dict[str, dict[str, Any]] = {f"{r[0]}/{r[1]}": dict(zip(_R, r)) for r in (
    ("glm-8k1k-c64-mtp-r1", "j2", "615848aa", "C64", None, 1, "c64_k1", "calibration",
     1056.37, 314.61, 640, 21.09, 11711, 38.70, 13055, 192, 1270.95, 1.858),
    ("glm-8k1k-c64-mtp", "j5", "0e263765", "C64", None, 1, "c64_k1", "held-out",
     1057.02, 314.41, 640, 21.08, 11718, 38.72, 13035, 192, 1270.75, 1.858),
    ("glm-8k1k-c32-mtp-r1", "j8", "664c3cad", "C32", None, 3, "c32_k3", "calibration",
     864.09, 191.55, 320, 13.93, 6060, 41.28, 7993, 96, 1252.9, 2.993),
    ("glm-8k1k-c8-mtp-r1", "j5", "4b2aa1c2", "C8", _B8K3, 3, "c8_k3", "calibration",
     350.34, 117.54, 80, 10.62, 1555, 31.60, 7850, 24, 1263.15, 2.994),
    ("glm-8k1k-c16-mtp-r1", "j4", "5eb50b7b", "C16", _B8K3, 3, "c8_k3", "cross",
     605.11, 136.49, 160, 11.20, 3247, 33.22, 7998, 48, 1256.75, 2.993),
    ("glm-8k1k-i15-gpu-mtp", "j21", "b023585e", "C128", None, 1, "c128_k1_channel", "calibration",
     1351.78, 491.61, 1280, 28.46, 22613, 52.45, 13064, 384, 1276.4, 1.858),
    ("glm-8k1k-i15-gpu", "j31", "607f768b", "C128", {"mtp_k": 0}, 0, "c128_k0", "calibration",
     1175.23, 565.46, 1280, 36.30, 22721, 35.44, 24100, 384, 1271.3, None),
    ("glm-8k1k-i15-gpu", "j33", "607f768b", "C128", {"mtp_k": 0}, 0, "c128_k0", "held-out",
     1173.32, 566.38, 1280, 36.35, 22755, 35.52, 24092, 384, 1272.4, None),
    ("glm-8k1k-c1", "j49", "5f413543", "C1", L64_C1, 0, "c1_l64", "calibration",
     49.67, 104.78, 10, 9.81, 1354, 9.84, 11117, 24, 640.7, None),
    ("glm-8k1k-c1-mtp", "j2", "5200fee5", "C1", L64_C1, 0, "c1_l64", "held-out",
     50.28, 103.52, 10, 9.68, 1354, 9.71, 11117, 24, 640.8, None),
    ("glm-8k1k-c1", "j44", "123afd35", "C1", L64_C1, 0, "c1_l64", "held-out",
     48.23, 107.91, 10, 10.15, 1356, 10.18, 11117, 24, 640.7, None),
    ("glm-8k1k-c1", "j2", "ab21b775", "C1", {**DP_C1, "mtp_k": 0, "chunk": 4096}, 0, "c1_dp32_j2", "calibration",
     21.79, 238.90, 10, 24.26, 1348, 24.27, 11117, 24, 640.9, None),
    ("glm-8k1k-c1", "j15", "96e5dd0", "C1", _B16K1, 1, "c1_dp32_k1", "calibration",
     32.08, 162.26, 10, 16.27, 1092, 30.28, 5988, 12, 1007.2, 1.858),
    ("glm-8k1k-c1", "j30", "eb898f7", "C1", DP_C1, 3, "c1_dp32_k3_solo_hw", "calibration",
     54.73, 95.09, 10, 9.09, 1090, 27.23, 3720, 12, 1006.1, 2.993),
    ("glm-8k1k-c32-mtp-r1", "j2", "d4bf8fdb", "C32", _B8, 1, "c32_k1_b8", "calibration",
     748.95, 220.99, 320, 16.82, 6337, 31.07, 12944, 96, 1252.1, 1.858),
    ("glm-8k1k-c32-mtp", "j9", "46f8fa7b", "C32", _B8, 1, "c32_k1_b8", "held-out",
     751.35, 220.29, 320, 16.85, 6185, 31.10, 12871, 96, 1251.75, 1.858),
    ("glm-8k1k-c16-mtp-r1", "j2", "b19ee152", "C16", _B8, 1, "c32_k1_b8", "cross",
     453.06, 182.30, 160, 15.71, 3543, 28.92, 12931, 48, 1258.45, 1.858),
    ("glm-8k1k-c8-mtp-r1", "j2", "87ca85c0", "C8", _B8, 1, "c32_k1_b8", "cross",
     256.70, 160.42, 80, 14.99, 1798, 27.70, 12616, 24, 1255.05, 1.858),
    ("glm-8k1k-c8-mtp", "j6", "7def8bf0", "C8", _B8, 1, "c32_k1_b8", "cross",
     250.53, 164.37, 80, 15.25, 2014, 28.10, 12788, 24, 1255.4, 1.858),
)}


def reproduce(run: str) -> dict[str, Any]:
    """Replay one `MEASURED` run with its preset: {component: (replay, measured, residual)}."""
    m = MEASURED[run]
    res = run_infx_8k1k(m["profile"], PRESETS[m["preset"]], profile_overrides=m["overrides"], mtp_k=m["mtp_k"])
    reps = [r for r in res["replicas"] if r["steps_decode"]]  # C1 on two replicas: replica 1 serves nothing
    iters = sum(r["steps_decode"] for r in reps)
    pre = sum(r["steps_prefill"] for r in reps)
    sim = {
        "tput_per_chip": res["tput_per_chip"], "duration_s": res["duration_s"], "completed": res["completed"],
        "median_tpot_ms": res["median_tpot_ms"], "median_ttft_ms": res["median_ttft_ms"],
        "iter_ms": sum(r["decode_step_ms_mean"] * r["steps_decode"] for r in reps) / iters, "iterations": iters,
        "prefill_steps": pre, "prefill_ms": sum(r["prefill_step_ms_mean"] * r["steps_prefill"] for r in reps) / pre,
        "al": res["measured_al"],
    }
    return {k: (v, m[k], (v - m[k]) / m[k] if m[k] else None) for k, v in sim.items() if m.get(k) is not None}


# ── Expectations for the final 8k1k measures ──────────────────────────────────────────────────────────────────────────
# Per task: the served configuration at the expected final code and its preset. `band` is the headline range, as
# (low, high) relative to the replay's value. It holds the run-to-run spread of the calibration runs and the jitter
# of the routing order (about +-1%). It also holds what each prediction rests on: for C1 the port's step against the
# campaign's (9.71-10.18 ms in-service for l64 C1 runs; 10.44 ms device).
# The stop line is 0.90 x the replay's value: every calibration and held-out run is within 3.2% of its replay.
# The bands of main's configurations (calibration-8k1k-001b / 001c) also hold:
# - C64: the bf16-front shift, -0.5 (front kernel alone) to -1.8 ms (merlin vs campaign checks);
# - C1 on 32 ranks (plans 1 + 2 + 5, c1_dp32_k3_solo_hw): fitted to j30, the configuration's one run; a rerun with
#   its iteration 0.7 ms longer (the largest check-to-run offset seen on this layout, see C1_HW_ITER_MS) is -2.5%;
# - C16: merlin's k=3 B8 warm pairs against the campaign's, up to +0.7 ms an iteration.
# `glm-8k1k-c1` is C1 on the two 32-rank replicas (DP_C1), main's C1 before glm-8k1k-c1 plan 4. `glm-8k1k-c1@l64` is
# the latency layout without MTP (the l64 C1 band above). The C1 served since plan 4 (the latency layout with MTP k = 3
# and the cross-half prefill; glm-8k1k-c1 j29) has no expectation: the sim does not price the latency layout's MTP.
EXPECTATIONS: dict[str, dict[str, Any]] = {
    "glm-8k1k-c128": {"profile": "C128", "overrides": None, "mtp_k": 1, "preset": "c128_k1_channel",
                      "band": (-0.03, 0.02),
                      "basis": "i15-gpu-mtp j21 (per-channel experts, as merlin C128 serves them); no merlin run"},
    "glm-8k1k-c64": {"profile": "C64", "overrides": None, "mtp_k": 1, "preset": "c64_k1", "band": (-0.03, 0.02),
                     "basis": "c64-mtp-r1 j2, held-out c64-mtp j5; merlin C64 check j5 warm steps match"},
    "glm-8k1k-c32": {"profile": "C32", "overrides": None, "mtp_k": 3, "preset": "c32_k3", "band": (-0.03, 0.02),
                     "basis": "c32-mtp-r1 j8; merlin C32 checks j4 / j7 warm steps match"},
    "glm-8k1k-c8": {"profile": "C8", "overrides": _B8K3, "mtp_k": 3, "preset": "c8_k3", "band": (-0.03, 0.02),
                    "basis": "c8-mtp-r1 j5 (PR #115 config); cross-check C16 k=3 from the same table"},
    "glm-8k1k-c16": {"profile": "C16", "overrides": None, "mtp_k": 3, "preset": "c16_k3", "band": (-0.03, 0.02),
                     "basis": "c16-mtp-r1 j4 (5eb50b7b; main's C16 configuration and switches); c8_k3 prices it -1.7%"},
    "glm-8k1k-c1": {"profile": "C1", "overrides": DP_C1, "mtp_k": 3, "preset": "c1_dp32_k3_solo_hw",
                    "band": (-0.03, 0.02),
                    "basis": "merlin glm-8k1k-c1 j30 (eb898f7: plans 1 + 2 + 5 at 455015c), replayed at -0.1%"},
    "glm-8k1k-c1@l64": {"profile": "C1", "overrides": L64_C1, "mtp_k": 0, "preset": "c1_l64", "band": (-0.06, 0.02),
                        "basis": "campaign l64 C1 j49 at the served commit the port names (5f413543); no merlin l64 "
                                 "run"},
}
# Main's C64 serves the bf16 pooled-key DSA front, and the c64_k1 runs served the fp32 one (PK_BF16_VS_FP32_MS).
EXPECTATIONS["glm-8k1k-c64"] = {
    "profile": "C64", "overrides": None, "mtp_k": 1, "preset": "c64_k1_bf16", "band": (-0.03, 0.03),
    "basis": "c64-mtp-r1 j2, held-out c64-mtp j5 (fp32 DSA front) + main's bf16 front (-1.0 ms)"}


def expectation(task: str) -> dict[str, Any]:
    """The replay's expectation for one final 8k1k measure: the headline with its range and stop line, the
    components, and per replica the wave release times (s after the first release) to watch the run by."""
    e = EXPECTATIONS[task]
    res = run_infx_8k1k(e["profile"], PRESETS[e["preset"]], profile_overrides=e["overrides"], mtp_k=e["mtp_k"])
    v = res["tput_per_chip"]
    lo, hi = v * (1 + e["band"][0]), v * (1 + e["band"][1])
    rel = res["replicas"][0]["wave_release_s"]
    periods = [b - a for a, b in zip(rel, rel[1:])]
    warm = periods[:WARMUPS_PER_CONC]
    timed = periods[WARMUPS_PER_CONC:]
    return {
        "task": task, **e, "tput_per_chip": v, "range": (lo, hi), "stop_line": 0.90 * v,
        "duration_s": res["duration_s"], "median_tpot_ms": res["median_tpot_ms"],
        "median_intvty": res["median_intvty"], "median_ttft_ms": res["median_ttft_ms"],
        "measured_al": res["measured_al"], "completed": res["completed"],
        "iter_ms": res["replicas"][0]["decode_step_ms_mean"], "prefill_ms": res["replicas"][0]["prefill_step_ms_mean"],
        "wave_release_s": rel, "warmup_wave_s": warm,
        "timed_wave_s": statistics.fmean(timed) if timed else None,
        # a timed wave period past this, held over 3 timed waves, puts the headline under the stop line
        "stop_wave_s": statistics.fmean(timed) / 0.90 if timed else None,
        "result": res,
    }


def main_cli(ns: Any, profile_overrides: dict[str, Any]) -> int:
    """`replay.py --trace infx-8k1k`: with `--infx-task`, a final measure's expectation, else one client run of
    `--profile` on `--infx-preset` (with `--profile-override` / `--mtp-k`)."""
    import json

    if ns.infx_task:
        out = expectation(ns.infx_task)
        lo, hi = out["range"]
        print(f"{ns.infx_task}: {out['tput_per_chip']:.1f} tok/s/chip (range {lo:.1f}-{hi:.1f}, stop line "
              f"{out['stop_line']:.1f}); {out['basis']}")
        print(f"  duration {out['duration_s']:.1f} s, median TPOT {out['median_tpot_ms']:.2f} ms (interactivity "
              f"{out['median_intvty']:.1f}), median TTFT {out['median_ttft_ms']:.0f} ms, AL {out['measured_al']}")
        print(f"  wave releases (s after the first, replica 0): {out['wave_release_s']}")
        print(f"  warm-up waves {[round(x, 2) for x in out['warmup_wave_s']]} s, timed wave {out['timed_wave_s']:.2f} s"
              f" (stop past {out['stop_wave_s']:.2f} s over 3 timed waves)")
    else:
        if not ns.infx_preset:
            raise SystemExit("--trace infx-8k1k needs --infx-task or --infx-preset")
        out = run_infx_8k1k(ns.profile, PRESETS[ns.infx_preset], profile_overrides=profile_overrides or None,
                            mtp_k=ns.mtp_k, mtp_al=ns.mtp_al)
        print(f"{ns.profile} on {ns.infx_preset}: {out['tput_per_chip']:.1f} tok/s/chip, {out['completed']} requests in "
              f"{out['duration_s']:.1f} s, median TPOT {out['median_tpot_ms']:.2f} ms, median TTFT "
              f"{out['median_ttft_ms']:.0f} ms, AL {out['measured_al']}")
        for i, r in enumerate(out["replicas"]):
            print(f"  replica {i}: {r['waves']} waves, {r['steps_decode']} iterations at {r['decode_step_ms_mean']} ms, "
                  f"{r['steps_prefill']} prefill steps at {r['prefill_step_ms_mean']} ms")
    if ns.json_out is not None:
        ns.json_out.parent.mkdir(parents=True, exist_ok=True)
        ns.json_out.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    return 0
