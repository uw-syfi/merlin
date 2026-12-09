"""Plan 4 (i15): pipelined decode steps with on-device token feedback.

The service's synchronous decode loop launches step n, collects its ids to the host (`Engine.collect`, which blocks
until the step's combine region has run) and only then uploads step n+1's tokens and launches it, so the device queue
drains to empty at every step boundary (~1 ms idle per step at 16 rows, j161). Here step n+1 is launched BEFORE step n
is collected, its input tokens gathered on the device from step n's greedy-id output:

    fed = cat(prev.out, [0])[idx]          prev.out: step n's r_combine output [world * n_prev] (int32, every rank)
    streams = r_embed(fed, ...)            exactly the embed region the synchronous step runs on the host's ids

`idx[i]` is the position of row i's previous token in `prev.out` (group g's copy at g * tp * n_prev + its row index in
step n, the copy `Engine.collect` reads) or `len(prev.out)` for a padding row (fed token 0, as the host pads). The fed
values are the same int32 ids the host would upload, so every region after the embed sees bitwise the same inputs.

The queue throttle deque is carried from step n into step n+1 (`StepHandle.keep[3]`): the device queue stays bounded
(at most _LAG + 1 executions waited on behind the newest) without draining at the step boundary. No other engine region,
op or order changes; this module adds one compiled region (`embed_fb`, one graph per (n_prev, B) pair). The layers run
through `Engine._layers` (plan 7's decode block regions when DECODE_BLOCKS) with plan 2's decode validity column.
"""

from __future__ import annotations

from collections import deque

import torch

from . import engine as E


def r_embed_fb(prev_out, idx, w_head, hc: int):
    """Step n+1's embed from step n's on-device ids: -> (streams as r_embed, the fed ids [B] int32)."""
    src = torch.cat([prev_out, torch.zeros(1, dtype=prev_out.dtype, device=prev_out.device)])
    fed = src[idx.long()]
    return E.r_embed(fed, w_head, hc), fed


def feedback_index(eng, prev_n: int, src_rows: list[int], B: int) -> tuple:
    """Row i of this rank's group -> index into the previous step's output (`src_rows[i]`: the row's index in the
    previous step's group batch); padding rows -> len(prev.out) (the appended zero)."""
    base = eng.group * eng.tp * prev_n
    n_src = eng.world * prev_n
    return tuple(base + j for j in src_rows) + (n_src,) * (B - len(src_rows))


def decode_launch_fb(eng, batches, prev, src_rows: list[list[int]]):
    """Enqueue one decode step whose tokens are step `prev`'s greedy ids, gathered on the device. `batches` as
    `Engine.decode_launch` (the rows' `token` fields are ignored); `src_rows[g][i]` = the index of group g's row i in
    `prev`'s group-g batch. `prev` must not have been collected yet (its throttle deque is carried on)."""
    assert len(src_rows) == len(batches)
    assert prev.kind == "decode" and prev.keep is not None, "the previous step must be an uncollected decode step"
    if getattr(eng, "l64", None) is not None:  # the latency layout's rows, fed from the previous step's ids
        if eng.ecfg.l64_rows == 1:
            return eng.l64_decode_launch(batches, fed=prev.out, pend=prev.keep[2])
        return eng.l64_decode_launch(batches, pend=prev.keep[2], src_rows=src_rows, prev=prev)
    assert len(batches) == eng.dp
    e = eng.ecfg
    B, Cb = e.decode_shape(max(len(b) for b in batches), max((r.pos for b in batches for r in b), default=0))
    rows = batches[eng.group]
    assert len(src_rows[eng.group]) == len(rows)
    pad = B - len(rows)
    meta = eng.decode_meta(rows, B, Cb)
    # i15 plan 2: the planned step's decode validity column, as `Engine.decode_launch` builds it from its batches. A
    # zombie row (its request ended on EOS at the previous step, unknown when this step is planned) is a real row here:
    # it routes like any row, its token is dropped by the scheduler; only the bucket's empty rows are masked.
    meta.update(eng._decode_keep(B, [len(b) for b in batches]))
    idx = eng._staged("fb_idx", feedback_index(eng, prev.n, src_rows[eng.group], B))
    head_rows = eng._staged("rows", tuple(range(B)))
    pend: deque = prev.keep[3]
    streams, fed = eng._compiled("embed_fb", r_embed_fb)(prev.out, idx, eng.w_head, eng.cfg.hc_mult)
    eng._throttle(pend, streams)
    streams = eng._layers(streams, "decode", meta, pend)
    out = eng._launch_head(streams, head_rows, pend)
    return E.StepHandle("decode", out, B, (fed, meta, head_rows, pend, prev.out, idx), ("decode", B, Cb),
                        [len(b) for b in batches], streams)
