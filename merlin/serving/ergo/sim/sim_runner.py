"""Virtual-clock `ModelRunner` driving Ergo's real Python scheduler on calibrated step times.

Unlike a standalone simulator that re-implements scheduling in another language,
`ErgoSimRunner` plugs directly into Ergo's actual `Scheduler`, `BatchSpecScheduler`,
`KVGroup` prefix cache, host KV tier, and `StepLoop`. On every `StepBatch`, it:

1. Summarizes the batch (`summarize_step_batch`) into a `merlin.sim.StepSummary`.
2. Prices the step through `ErgoCostModel` (or any `merlin.sim.StepCostModel`) and advances
   a deterministic `VirtualClock`.
3. Emits deterministic tokens — including multi-rid `SpecOut(tokens, drafts)` for batched
   DSPARK (`BatchSpecScheduler`) with a configurable acceptance rate matching hardware.

Zero PyTorch or Neuron SDK imports required.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any

from merlin.serving.ergo.dspark.accept import SpecOut
from merlin.serving.ergo.neuron.engine.batch import ModelRunner, StepBatch
from merlin.sim.runner import SimTimingAdapter, VirtualClock
from merlin.sim.schema import StepCost, StepCostModel, StepSummary

from .cost_model import ErgoCostConfig, ErgoCostModel


def summarize_step_batch(batch: StepBatch, groups_total: int, after_decode: bool = False) -> StepSummary:
    """Convert a real Ergo `StepBatch` into a `merlin.sim.StepSummary`."""
    seqs = batch.seqs
    groups_busy = len({s.group for s in seqs}) if seqs else 0
    prefill_seqs = [s for s in seqs if s.n > 1]
    decode_seqs = [s for s in seqs if s.n == 1]

    prefill_tokens = sum(s.n for s in prefill_seqs)
    is_sp = len(prefill_seqs) > 1 and len({s.rid for s in prefill_seqs}) == 1
    decode_rows = len(decode_seqs)
    distinct_decode_rids = len({s.rid for s in decode_seqs})

    spec = getattr(batch, "spec", None) or {}
    verify_blocks = sum(1 for info in spec.values() if info.get("drafts") is not None)
    draft_tokens = max((len(info.get("drafts") or ()) for info in spec.values()), default=0)

    if prefill_tokens > 0 and decode_rows == 0:
        step_kind = "prefill"
    elif verify_blocks > 0:
        step_kind = "verify"
    elif decode_rows > 0:
        step_kind = "decode"
    else:
        step_kind = batch.kind

    ends = [s.end for s in seqs]
    max_ctx = max(ends) if ends else 0
    mean_ctx = int(sum(ends) / len(ends)) if ends else 0

    fills = 0  # (both pools: the recorded steps' op counts, which the per-page cost was fitted on, hold both)
    spills = 0
    for gops in batch.ops:
        for op in gops:
            if op[0] == "fill":
                fills += 1
            elif op[0] == "spill":
                spills += 1

    ctx_of: dict[int, int] = {}
    rows_of: dict[int, int] = {}
    for s in decode_seqs:
        ctx_of[s.rid] = max(ctx_of.get(s.rid, 0), s.end)
        rows_of[s.group] = rows_of.get(s.group, 0) + 1

    return StepSummary(
        step_kind=step_kind,
        groups_total=groups_total,
        groups_busy=max(1, groups_busy),
        is_sp=is_sp,
        prefill_tokens=prefill_tokens,
        prefill_chunk=max((s.n for s in prefill_seqs), default=0),
        decode_rows=decode_rows,
        decode_seqs=distinct_decode_rids,
        verify_blocks=verify_blocks,
        draft_tokens=draft_tokens,
        max_context=max_ctx,
        mean_context=mean_ctx,
        host_kv_fills=fills,
        host_kv_spills=spills,
        extra={
            "context_tokens": sum(ctx_of.values()),  # each decoding sequence's own context, once
            "piece_context": sum(s.end for s in prefill_seqs),
            "max_group_rows": max(rows_of.values(), default=0),
            "after_decode": after_decode,
        },
    )


def _det_token(rid: int, pos: int) -> int:
    """Fast deterministic non-EOS synthetic token id for replay."""
    h = hashlib.blake2b(f"{rid}:{pos}".encode(), digest_size=4).digest()
    return 1000 + (int.from_bytes(h, "little") % 50_000)


class AcceptProcess:
    """Draft acceptance token by token, from the request's own history: P(accept) follows two moving averages of its
    past outcomes. Text that drafts well (repetition, copied code) stays so across single rejections, and long outputs
    spend most of their tokens there.

    One logistic fit on the recorded verify blocks of j1048 (n = 3 / 6) and j1049 (n = 3), first half of each run's
    requests: acceptance belongs to the model and its text, not to the profile. Free-running at n = 3 it gives 3.0-3.2
    tokens per block on j1049's other requests (measured 3.11). A constant acceptance gives every request the same
    speed, although tokens per block span 2.4-4.4 (p10-p90) across C32's requests, and P90 interactivity is the slow
    tail: at C32 it read 35 % high with one constant and 10 % high with this process."""

    DECAY = (0.9, 0.98)
    START = 0.75
    BIAS, W_SHORT, W_LONG, W_LOGIT = 1.147, 2.944, -4.559, 1.094  # the last on logit(long average)

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self._state: dict[int, list] = {}  # rid -> [rng, short average, long average]

    def probability(self, short: float, long: float) -> float:
        z = self.BIAS + self.W_SHORT * short + self.W_LONG * long
        z += self.W_LOGIT * math.log(max(long, 1e-3) / max(1.0 - long, 2e-3))
        return 1.0 / (1.0 + math.exp(-z))

    def accept(self, rid: int, n: int) -> int:
        st = self._state.get(rid)
        if st is None:
            st = self._state[rid] = [random.Random(f"{self.seed}:{rid}"), self.START, self.START]
        for k in range(n):
            hit = st[0].random() < self.probability(st[1], st[2])
            for i, d in enumerate(self.DECAY, 1):
                st[i] = d * st[i] + (1.0 - d) * hit
            if not hit:
                return k
        return n

    def forget(self, rid: int) -> None:
        self._state.pop(rid, None)


class ForcedAccept:
    """Forced acceptance (SemiAnalysis's speed-run rule): a verify block of n drafts commits a fixed mean number of
    tokens (`lengths[n - 1]`, bonus token included) whatever the text. Error diffusion per request and draft length:
    each block commits one of the two integers around the mean. The seed only sets where each request's diffusion
    starts."""

    LENGTHS = (1.85, 2.52, 3.06, 3.44, 3.73, 3.96, 4.07, 4.28)  # n = 1 .. 8

    def __init__(self, lengths: tuple[float, ...] = LENGTHS, seed: int = 0) -> None:
        if any(not 1.0 <= al <= n + 1 for n, al in enumerate(lengths, 1)):
            raise ValueError(f"acceptance lengths {lengths}: length n must be within 1 .. n + 1")
        self.lengths, self.seed = tuple(lengths), seed
        self._owed: dict[int, dict[int, float]] = {}  # rid -> n -> accepted drafts owed so far

    def accept(self, rid: int, n: int) -> int:
        if n > len(self.lengths):
            raise ValueError(f"no forced acceptance length for {n} drafts")
        owed = self._owed.setdefault(rid, {})
        if n not in owed:
            owed[n] = random.Random(f"{self.seed}:{rid}:{n}").random()
        owed[n] += self.lengths[n - 1] - 1.0
        k = min(n, int(owed[n] + 1e-9))
        owed[n] -= k
        return k

    def forget(self, rid: int) -> None:
        self._owed.pop(rid, None)


class ErgoSimRunner(ModelRunner):
    """Virtual-clock `ModelRunner` for CPU replay of Ergo's real scheduler and KV cache."""

    def __init__(
        self,
        groups: int,
        global_pages: int,
        local_pages: int,
        max_seqs: int,
        cost_model: StepCostModel | None = None,
        *,
        chips: int = 16,
        cp: int = 1,
        split_from: int | None = None,
        split_rep: int | None = None,
        dspark_n: int = 0,
        mean_accept_drafts: float = 2.0,
        clock: VirtualClock | None = None,
        accept: AcceptProcess | ForcedAccept | None = None,
    ) -> None:
        self.groups = groups
        self.cost_model = cost_model or ErgoCostModel(ErgoCostConfig.c32_dspark())
        self.timing = SimTimingAdapter(self.cost_model, chips=chips, clock=clock)
        self.dspark_n = dspark_n
        # mean_accept_drafts = E[accepted drafts] out of dspark_n (e.g. 2.0 -> 3.0 tokens/verify block).
        self.mean_accept_drafts = max(0.0, min(float(dspark_n), float(mean_accept_drafts)))
        self.cap: dict[str, Any] = dict(
            groups=groups,
            global_pages=global_pages,
            local_pages=local_pages,
            max_seqs=max_seqs,
            cp=cp,
            page_bytes={"g": 1 << 20, "l": 3 << 20},
        )
        if split_from is not None:
            self.cap["split_from"] = split_from
        if split_rep is not None:
            self.cap["split_rep"] = split_rep
        self.last_cost: StepCost | None = None
        self.last_summary: StepSummary | None = None
        self._verify_counter = 0
        self.accept = accept  # None: every block of every request accepts `mean_accept_drafts` on average
        self._last_kind = ""
        self._host_tier_used = False  # a page was spilled: the host tier has begun to grow

    def kv_capacity(self) -> dict[str, Any]:
        return dict(self.cap)

    def _accept_count(self, n_drafts: int) -> int:
        """Deterministic quasi-periodic accept count matching `mean_accept_drafts`."""
        if n_drafts <= 0:
            return 0
        target = max(0.0, min(float(n_drafts), self.mean_accept_drafts))
        lo = int(target)
        frac = target - lo
        self._verify_counter += 1
        # Balanced Bresenham-like rounding so average matches `target` tightly over any run length.
        hi_prev = int((self._verify_counter - 1) * frac)
        hi_now = int(self._verify_counter * frac)
        return min(n_drafts, lo + (1 if hi_now > hi_prev else 0))

    def step(self, batch: StepBatch) -> dict[int, Any]:
        summary = summarize_step_batch(batch, self.groups, after_decode=self._last_kind in ("decode", "verify"))
        self._last_kind = summary.step_kind
        self._host_tier_used = self._host_tier_used or summary.host_kv_spills > 0
        summary.extra["host_tier_used"] = self._host_tier_used
        cost = self.timing.record_step(summary)
        self.last_summary = summary
        self.last_cost = cost

        spec = getattr(batch, "spec", None) or {}
        by_rid: dict[int, list] = {}
        for s in batch.seqs:
            by_rid.setdefault(s.rid, []).append(s)

        out: dict[int, Any] = {}
        for rid, seqs in by_rid.items():
            samp = sorted((s for s in seqs if s.sample), key=lambda s: s.start)
            if not samp:
                continue
            if rid not in spec:
                out[rid] = _det_token(rid, samp[-1].end)
                continue

            info = spec[rid]
            drafts = info.get("drafts")
            n = int(info.get("n", self.dspark_n or (len(drafts) if drafts else 0)))
            if drafts is not None and len(samp) > 1:
                k = self.accept.accept(rid, len(drafts)) if self.accept else self._accept_count(len(drafts))
                toks: list[int] = []
                for idx, s in enumerate(samp):
                    if idx < k:
                        toks.append(int(drafts[idx]))
                    elif idx == k:
                        # Force mismatch at position k (when k < len(drafts)) so accept_len == k.
                        cand = _det_token(rid, s.end)
                        if idx < len(drafts) and cand == int(drafts[idx]):
                            cand += 1
                        toks.append(cand)
                    else:
                        toks.append(_det_token(rid, s.end))
                next_pos = samp[0].start + k + 2
                next_drafts = [_det_token(rid, next_pos + j) for j in range(n)]
                out[rid] = SpecOut(toks, next_drafts)
            else:
                tok = _det_token(rid, samp[-1].end)
                next_drafts = [_det_token(rid, samp[-1].end + 1 + j) for j in range(n)]
                out[rid] = SpecOut([tok], next_drafts)
        return out


def build_engine(prof: Any, cost_model: StepCostModel, *, mean_accept_drafts: float = 2.0,
                 accept: AcceptProcess | ForcedAccept | None = None, scheduler_factory: Any = None) -> tuple[ErgoSimRunner, Any]:
    """The runner and the real scheduler of a (resolved) service profile, sharing one virtual clock."""
    from merlin.serving.ergo.neuron.engine import layout as LY
    from merlin.serving.ergo.service.scheduler import make_scheduler

    lay = LY.get(prof.layout)
    # As served (engine/runner.build_rank_engine): with the KV split the pool has two stripes per DP group, and each rank
    # keeps one scratch page per pool. Without the second stripe the split is ignored and short contexts get every page.
    cp = lay.attn_dp * (2 if lay.kv_split else 1) if lay.global_cp_over_dp else 1
    pages_g, pages_l = prof.global_pages - 1, prof.local_pages - 1
    split_from = (lay.kv_split_from // 128) if (lay.kv_split and lay.kv_split_from) else None
    split_rep = lay.kv_split_rep_pages if (lay.kv_split and lay.kv_split_rep_pages) else None
    runner = ErgoSimRunner(
        groups=lay.attn_dp, global_pages=pages_g, local_pages=pages_l, max_seqs=prof.max_seqs,
        cost_model=cost_model, cp=cp, split_from=split_from, split_rep=split_rep, dspark_n=prof.dspark_n,
        mean_accept_drafts=mean_accept_drafts, accept=accept,
    )
    sched = (scheduler_factory or make_scheduler)(
        prof, lay.attn_dp, pages_g, pages_l, max_seqs=prof.max_seqs, cp=cp, split_from=split_from,
        split_rep=split_rep, clock=lambda: runner.timing.clock.now_s,
    )
    return runner, sched
