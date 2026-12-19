"""Plan 100: occupancy-matched decode buckets for the P/D decode pool (PDDecodeProfile.decode_rungs, default off), used
with a bucket ladder such as decode_buckets (16, 24) (or (12, 16, 24)).

The decode step is one SPMD program on every rank of the pool (TP4 x DP8 x EP32: the MoE collectives are shared), so
its bucket B is one for the whole pool, set by the largest DP group (Engine._decode_begin: pick_bucket over nmax).
With a fixed B24 the pool pays 24 rows per group at any occupancy; a ladder runs the smallest rung that holds the
largest group, so the gain depends on keeping the largest group small. Three parts, all off unless the profile
turns them on:

- **Rung** (`DecodeRungs`, the scheduler's): one B per decode step for the pool. It grows at once to the rung the
  step's largest group needs; it shrinks only after `hold` consecutive steps fit a lower rung (to the largest rung
  those steps needed), so the pool does not flap between programs. The update is a function of the step's live rows
  (replicated state), once per launched decode step: PDDecodeScheduler.step passes it to Engine.decode_step; the
  lookahead loop peeks it for decode_prepare (the step's composed rows) and commits it at decode_launch (its live
  rows: the same rows the synchronous loop decodes), so both loops run the same B sequence. The rung never limits
  admission: a group still admits up to max_seqs (the top rung), so the pool keeps its 8 x 24 = 192 seats.
- **Placement** (PDDecodeScheduler._choose_chip): a new request goes to its chip as before (the deepest retention
  match of at least MATCH_MIN tokens, else the least loaded chip), unless that chip's load (running + importing +
  queued + announced) is at the placement cap while another chip is under it; then it goes to the best chip under
  the cap by the same order (and loses its decode-side cached prefix c_d on its home chip: a longer transfer). The
  cap is the smallest rung that holds the pool's load plus this request spread evenly (`DecodeRungs.cap`); at the top
  rung there is no cap (the base rule), so no request is ever refused or held for want of a group: when every chip
  is at the cap the request goes home and the rung grows.
- **Warm-up** (PDDecodeProfile.grid, Engine.decode_grid): the top rung is warmed at every context bucket, the lower
  rungs only at the largest context bucket (the served steps run C 262144); a step whose (B, C) is not warmed
  launches the smallest warmed C above it at the same B, else a larger warmed B (config.warmed_shape), so nothing
  compiles at its first launch.

Knobs: the profile's decode_rung_hold (steps that must fit a lower rung before the pool steps down; RUNG_HOLD 64:
~4-5 s at 65-80 ms per step) and RUNG_SLACK (seats the pool keeps free under a lower rung before it is the placement
cap: 0).
"""

from __future__ import annotations

from merlin.serving.qwen3_8_flash_next.neuron.engine.config import pick_bucket

RUNG_HOLD = 64
RUNG_SLACK = 0


def decode_grid(decode_buckets, context_buckets, rungs: bool = False) -> frozenset:
    """The warmed decode (B, C) shapes: every bucket at every context bucket (rungs off: the base grid); with rungs,
    the top rung at every context bucket and the lower rungs at the largest context bucket only."""
    if not rungs:
        return frozenset((B, C) for B in decode_buckets for C in context_buckets)
    top, c_max = max(decode_buckets), max(context_buckets)
    return frozenset((B, C) for B in decode_buckets for C in context_buckets if B == top or C == c_max)


class DecodeRungs:
    """The pool's decode rung (module docstring). ladder: the engine's decode buckets up to max_seqs (the top rung
    holds every admitted request of a group); groups: the pool's DP groups."""

    def __init__(self, ladder, groups: int, hold: int = RUNG_HOLD, slack: int = RUNG_SLACK):
        self.ladder = tuple(sorted(set(ladder)))
        assert self.ladder and hold >= 1 and groups >= 1 and slack >= 0, (ladder, groups, hold, slack)
        self.top = self.ladder[-1]
        self.G, self.hold, self.slack = groups, hold, slack
        self.rung = self.ladder[0]  # the first decode step grows it to what its largest group needs
        self.fit = 0  # consecutive steps that fit a lower rung
        self.fit_need = 0  # the largest rung those steps needed
        # steps / ups / downs: launched decode steps and rung changes; repicks: lookahead steps prepared at another
        # rung (a row of the step in flight finished: a prep miss); placed / diverted / diverted_hits /
        # diverted_tokens / capped_home: PDDecodeScheduler._place_capped
        self.counters = dict(steps=0, ups=0, downs=0, repicks=0, placed=0, diverted=0, diverted_hits=0,
                             diverted_tokens=0, capped_home=0)
        self.steps_at = {b: 0 for b in self.ladder}
        self.nmax_hist = [0] * (self.top + 1)  # decode steps by their largest group's requests

    def need(self, nmax: int) -> int:
        """The smallest rung holding a group of nmax requests (raises above the top rung, as pick_bucket does)."""
        return pick_bucket(self.ladder, max(1, nmax))

    def _next(self, nmax: int) -> tuple[int, int, int]:
        need = self.need(nmax)
        if need >= self.rung:
            return need, 0, 0
        fit, fit_need = self.fit + 1, max(self.fit_need, need)
        if fit >= self.hold:
            return fit_need, 0, 0
        return self.rung, fit, fit_need

    def peek(self, nmax: int) -> int:
        """The B `step(nmax)` would return, without moving the state (the lookahead's prepare)."""
        return self._next(nmax)[0]

    def step(self, nmax: int) -> int:
        """One launched decode step whose largest group holds nmax requests: its B (>= need(nmax))."""
        rung, self.fit, self.fit_need = self._next(nmax)
        c = self.counters
        if rung > self.rung:
            c["ups"] += 1
        elif rung < self.rung:
            c["downs"] += 1
        self.rung = rung
        c["steps"] += 1
        self.steps_at[rung] += 1
        self.nmax_hist[min(nmax, self.top)] += 1
        return rung

    def cap(self, load: int) -> int:
        """The placement cap for one more request when the pool holds `load` (running + importing + queued +
        announced): the smallest rung r with load + 1 + slack <= G x r, the top rung when none."""
        for r in self.ladder:
            if load + 1 + self.slack <= self.G * r:
                return r
        return self.top

    def place(self, keys, loads) -> int:
        """The chip for one new request, from PDDecodeScheduler._choose_chip's per-chip sort keys (the base rule: the
        smallest key) and loads: the base choice, unless its load is at the cap while another chip is under it; then
        the smallest key among the chips under the cap."""
        best = min(range(len(keys)), key=keys.__getitem__)
        c = self.counters
        c["placed"] += 1
        cap = self.cap(sum(loads))
        if cap >= self.top or loads[best] < cap:
            return best
        room = [g for g, n in enumerate(loads) if n < cap]
        if not room:  # cannot happen below the top rung (load + 1 <= G x cap): never refused, the base choice
            c["capped_home"] += 1
            return best
        c["diverted"] += 1
        return min(room, key=keys.__getitem__)

    def stats(self) -> dict:
        h = self.nmax_hist
        return dict(ladder=list(self.ladder), hold=self.hold, slack=self.slack, rung=self.rung, fit=self.fit,
                    steps_at={str(b): n for b, n in self.steps_at.items()}, **self.counters,
                    nmax_hist={str(n): k for n, k in enumerate(h) if k})


def make_rungs(profile, groups: int, max_seqs: int) -> DecodeRungs | None:
    """The scheduler's DecodeRungs when the profile turns them on (PDDecodeProfile.decode_rungs; ladder: the
    profile's decode buckets up to max_seqs and the bucket holding max_seqs), else None."""
    if not getattr(profile, "decode_rungs", False):
        return None
    bs = tuple(sorted(profile.decode_buckets))
    top = pick_bucket(bs, max_seqs)
    return DecodeRungs([b for b in bs if b <= top], groups, hold=getattr(profile, "decode_rung_hold", RUNG_HOLD),
                       slack=RUNG_SLACK)
