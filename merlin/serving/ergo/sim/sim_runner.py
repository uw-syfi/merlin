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
from typing import Any

from merlin.serving.ergo.dspark.accept import SpecOut
from merlin.serving.ergo.neuron.engine.batch import ModelRunner, StepBatch
from merlin.sim.runner import SimTimingAdapter, VirtualClock
from merlin.sim.schema import StepCost, StepCostModel, StepSummary

from .cost_model import ErgoCostConfig, ErgoCostModel


def summarize_step_batch(batch: StepBatch, groups_total: int) -> StepSummary:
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

    fills = 0
    spills = 0
    for gops in batch.ops:
        for op in gops:
            if op[0] == "fill" and op[1] == "g":
                fills += 1
            elif op[0] == "spill" and op[1] == "g":
                spills += 1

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
    )


def _det_token(rid: int, pos: int) -> int:
    """Fast deterministic non-EOS synthetic token id for replay."""
    h = hashlib.blake2b(f"{rid}:{pos}".encode(), digest_size=4).digest()
    return 1000 + (int.from_bytes(h, "little") % 50_000)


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
        summary = summarize_step_batch(batch, self.groups)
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
                k = self._accept_count(len(drafts))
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
