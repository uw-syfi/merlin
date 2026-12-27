"""C1's speculative decoding with one to a few live requests (profile dspark_batch = 2): the scheduler; the drafter is
dspark/switch.py.

One live request runs the lone path: `DSparkScheduler`'s verify block (one piece per DP group, pipelined, fused local
attention, 16-layer regions). Two or more live requests run `BatchSpecScheduler`'s verify blocks (a request's n + 1
rows in its own DP group). The mode is a function of the number of requests, so it can change at any step in the middle
of a request:

  lone -> batched   the pipeline is drained (`schedule_ahead` declines once a second request exists) and the helper
                    rings are freed (`_end_streak`). The drafts at hand stay valid.
  batched -> lone   the next verify step starts a streak (KV op "lsync" fills the helper rings).

The drafter has one context slot per DP group (dspark_track_per_group = 1). A second request in the same group is
untracked: it decodes one plain row per step until the slot is free, then takes it with an empty draft context.

Neither mode decides an accept here: both take k from dspark/accept.accept_len on the host and from the drafter's
accept_b / prop_layers on the device, and every block's draft length is its spec entry's "n".

Every spec entry carries "slot"; a batched step's also carry "g" (the owner group, as C32's). The engine
runs a decode step with several rows in a group as a wide step (`NeuronOps._is_wide`): always the 32-row launch in
2-layer regions with local_attn=nkiv and the shared KV read, whatever the number of real rows. C32 serves that shape
token-exact (j938); dspark/switch_check.py checks it in C1's layout (FP8 experts, BF16 KV) on the device. Tokens are the target's argmax in both modes; the rings only affect acceptance."""

from __future__ import annotations

from merlin.serving.ergo.dspark.sched import DSparkScheduler

from .scheduler import Scheduler
from .spec_batch import BatchSpecScheduler


def is_batched(spec) -> bool:
    """Whether a step's spec was made by the batched path."""
    return any("g" in info for info in (spec or {}).values())


class SwitchSpecScheduler(DSparkScheduler, BatchSpecScheduler):
    def __init__(self, prof, groups: int, *a, **k):
        super().__init__(prof, groups, *a, **k)
        self.stats.update(spec_to_batched=0, spec_to_lone=0)
        self._batched = False

    def _decode_rows(self) -> int:
        return self.max_seqs  # every decoding request of a group (prof.max_decode_rows is the lone path's)

    def _plain(self):
        return Scheduler.schedule(self)

    # ------------------------------------------------------------------ steps
    def schedule(self):
        self.admit()
        batched = len(self.reqs) > 1
        if self.reqs and batched != self._batched:
            self._batched = batched
            self.stats["spec_to_batched" if batched else "spec_to_lone"] += 1
        for r in sorted((r for rs in self.running for r in rs), key=lambda r: r.admit_no):
            if r.rid not in self.slots:
                self._track(r)  # (admitted while its group's slot was taken)
        if not batched:
            return self._with_slot(DSparkScheduler.schedule(self))
        self._end_streak()
        return BatchSpecScheduler.schedule(self)

    def _with_slot(self, b):
        for rid, info in ((b.spec if b is not None else None) or {}).items():
            if rid in self.slots:
                info["slot"] = self.slots[rid]
        return b

    def schedule_ahead(self, inflight):
        return None if is_batched(inflight.spec) else self._with_slot(DSparkScheduler.schedule_ahead(self, inflight))

    def complete(self, batch, tokens: dict) -> list:
        cls = BatchSpecScheduler if is_batched(batch.spec) else DSparkScheduler
        return cls.complete(self, batch, tokens)
