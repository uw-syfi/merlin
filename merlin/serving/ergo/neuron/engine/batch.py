"""The step contract between the service scheduler and a model runner (pure Python: the service never imports torch).

One engine step runs every attention-DP group of a replica in lockstep. The scheduler hands the runner a `StepBatch`
(one `SeqRows` per sequence that runs this step, across all DP groups) plus the KV ops to apply before the step; the
runner returns the greedy next token of every sequence whose `sample` flag is set.

KV addressing (docs/INTERFACES.md "Attention kernel API" + "Service / KV layout"); per DP group two page pools, page =
PAGE_TOKENS (128) tokens of one layer (and of the rank's KV heads); a page id is the same in every layer of its kind
and on every rank of the group:
  global pool  global (full-attention, NoPE) layers. `gpages[j]` holds positions [128 j, 128 j + 128) of the sequence;
               it covers every position < start + n. Pages below the prefix-cache reuse point are shared (read-only).
  local pool   sliding-window layers. `lpages[i]` holds page index `lbase + i` (positions [128 (lbase+i), ...)); it
               covers the window the step needs: from page max(0, (start - 511) // 128) through the page of the last
               row (fresh pages for the chunk's new page indices). After the step the scheduler keeps the last
               RING_PAGES (5) page indices as the sequence's ring and returns the rest to the pool.
A step's rows of a sequence are positions [start, start + n) fed with `tokens`; their K/V are written to the slots
above before attention reads them (the kernels' order). Decode = n == 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

PAGE_TOKENS = 128
FEED = -1  # step pipelining: a decode row fed with this token takes the feeding step's token of the same rid
WINDOW = 512  # sliding window incl. the current token: key j visible to query i iff 0 <= i - j <= 511
RING_PAGES = 5  # local pages a sequence keeps between steps (window 512 + one page)


def window_first_page(pos: int, window: int = WINDOW, page: int = PAGE_TOKENS) -> int:
    """The first local page index the query at `pos` reads."""
    return max(0, pos - (window - 1)) // page


@dataclass
class SeqRows:
    rid: int
    group: int  # attention DP group
    start: int  # position of the first row
    tokens: list[int]  # fed tokens, positions start .. start + len - 1
    gpages: list[int]  # global page table, positional, covers [0, start + len)
    lbase: int  # page index of lpages[0]
    lpages: list[int]  # local pages for page indices lbase .. (start + len - 1) // 128
    sample: bool  # the next token after the last row is wanted (prefill end or decode)

    @property
    def n(self) -> int:
        return len(self.tokens)

    @property
    def end(self) -> int:
        return self.start + len(self.tokens)


def sp_mode(pieces: list[SeqRows]) -> bool:
    """Whether a prefill launch (at most one piece per DP group) is sequence parallel: some request has pieces in more
    than one group. The groups' local K / V are then all-gathered and each group writes the rows of its own request."""
    return len({s.rid for s in pieces}) < len(pieces)


@dataclass
class StepBatch:
    step: int
    kind: str  # "prefill" | "decode" | "mixed"
    seqs: list[SeqRows]
    ops: list[list[tuple]] = field(default_factory=list)  # per DP group, run before the step (see KV ops)
    feed: int = 0  # step pipelining: the step id whose tokens feed this step's [FEED] rows (0 = none)
    # dspark (docs/perf/dspark.md): rid -> {"n": N, "drafts": [d1..dN] | None} for the dspark-tracked request
    spec: dict = field(default_factory=dict)

    def rows(self) -> int:
        return sum(s.n for s in self.seqs)


def resolve_feed(batch: StepBatch, tokens: dict[int, int]) -> StepBatch:
    """The batch with its [FEED] rows fed on the host from the feeding step's {rid: token} (feed cleared)."""
    if not batch.feed:
        return batch
    return replace(batch, feed=0, seqs=[replace(s, tokens=[tokens[s.rid]]) if s.tokens == [FEED] else s
                                        for s in batch.seqs])


class Done:
    """A step handle whose result is already known (ModelRunner.launch's synchronous default)."""

    def __init__(self, out: dict):
        self.out = out

    def result(self) -> dict:
        return self.out


# KV ops (per DP group, applied in order before the step's launch; every op names pages of that group's pools):
#   ("spill", pool, page, host_id)   copy page -> host store entry host_id (pool "g" | "l"), all layers, all ranks
#   ("fill", pool, host_id, page)    copy host entry -> page
#   ("hfree", host_id)               forget a host entry
# Device pages are never copied device-to-device: prefix reuse shares pages by id (refcounts live in the scheduler).


class ModelRunner:
    """What the service needs from an engine (the Neuron engine and the CPU stub implement it)."""

    def kv_capacity(self) -> dict:
        """{"groups": DP groups, "global_pages": per group, "local_pages": per group, "max_seqs": per group,
        "max_prefill_tokens": per step and group, "max_decode_rows": per group, "host_bytes": host tier budget,
        "page_bytes": {"g": bytes per global page per rank, "l": ...}}"""
        raise NotImplementedError

    def warmup(self, progress=None) -> None:
        """Compile / load everything; progress(done, total, label)."""

    def step(self, batch: StepBatch) -> dict[int, int]:
        """Run ops then the step; returns {rid: next token} for every sampled sequence (greedy)."""
        raise NotImplementedError

    def launch(self, batch: StepBatch, feed=None):
        """Step pipelining (INTERFACES "Step pipelining"; worker ERGO_PIPELINE=1): start `batch` and return a handle
        whose `.result()` is `step`'s {rid: token}. `feed` = the handle of the previous launch (step `batch.feed`):
        rows fed [FEED] take its token of the same rid. Default: synchronous, the feed resolved on the host."""
        if batch.feed:
            batch = resolve_feed(batch, feed.result())
        return Done(self.step(batch))

    def set_option(self, key: str, value) -> dict:
        """Runtime knob of the loaded engine (no reload): kernel variants, profiling, ... -> the options now in
        force. Unknown keys raise KeyError."""
        opts = self.__dict__.setdefault("options", {})
        opts[key] = value
        return dict(opts)

    def reset(self) -> None:
        """Forget every request-dependent state (host-tier store, device KV contents may be zeroed); weights and
        compiled graphs stay. The scheduler is rebuilt by the worker."""

    def close(self) -> None:
        pass
