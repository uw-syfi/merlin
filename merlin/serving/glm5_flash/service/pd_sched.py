"""glm-agentx-uc-c32 plan 15: the schedulers of the P/D pools (pure Python: no torch, no clocks, no engine).

Both are `ReplicaScheduler`s (every rank of a pool owns one and feeds it the same events and ids, as a colocated
replica's) with the P/D hand-off's hooks. They are plain Python so the GLM simulator (sim/pd_runner.py, plan 13) can
drive the real P/D path without the service: everything below is reachable through `apply_events`, `plan`,
`apply_tokens` / `apply_spec` and the documented methods; the data movement is an optional callback.

PrefillScheduler (the prefill pool):
- A request prefills prompt[:L - 2] when the deployment runs MTP (L >= 3: its prompt-tail pair is the decode pool's
  first iteration, the colocated numerics), else prompt[:L - 1] (a one-token prompt: the prompt, whose prefill head
  emits token 1, as colocated). Nothing decodes there: no decode step or MTP iteration is ever planned, and the
  prefill / decode alternation, the coalescing hold and decode priority never wait for one. The pick among pending
  chunks (round-robin; shortest-remaining-first is plan 10's) and keep-on-hit (plan 8's) are ReplicaScheduler's.
- Its arena span is the prompt's (`arena_span(L, 1, k)`, the simulator's max_tokens 1): it never writes past it.
- A request whose last chunk is done is PREFILLED: it keeps its slot and extent for the hand-off and is listed once
  (`take_prefilled`: a `Handoff`).
- The prefill-only completion (`handed_off(rid)`): the slot is freed and the extent goes back to the prefix cache,
  which keeps the reusable prefix (its KDA snapshot) as when a colocated request finishes; no prompt-tail iteration
  runs. The event ("pd_export", rid, xfer) runs the callback `export(seq, xfer, ops)` (ops: the queued prefix-cache
  ops, `take_ops`, which run first; nothing is in flight on this pool at an event boundary) then completes it; an
  export that returns False streams on (plan 12's pieces): the request keeps its slot and extent until the event
  ("pd_export_done", rid). A cancel while it streams completes it at that event.
DecodeScheduler (the decode pool; no prefix cache, no prefill):
- ("pd_import", rid, prompt, max_tokens, ignore_eos, handoff, xfer) (or `submit_import`) queues a handed-off request
  prefilled to n = handoff.n. The decode-only admission seats it at position n, lowest slot first, in a DP group with a
  free request slot (the row-bucket rule as its inputs: `max_rows` requests per group, the profile's rows_per_group,
  and the verify-capable slots of ecfg.spec_rows at k + 1 rows each: plan 11's (16, 24, 32) with 8 seats) and arena
  room for its whole span (`arena_span(L, max_tokens, k)`: a contiguous first fit of whole stripes). WHICH group is one
  pure function, `pick_group` (plan 16's hook): the least loaded, on a tie the groups `near` its prefill group (NUMA:
  pd_roles.near_groups), then the lowest index. WHICH queued request goes next is the profile's rule
  (Profile.decode_admit, `admit`):
  - "fifo": in order; a head that fits nowhere holds the queue (a long request is never overtaken).
  - "backfill" (glm-agentx-uc-c32 plan 41, EASY backfilling with one reservation): every pass scans the whole queue in
    order. The oldest request that fits nowhere while some group has a free seat is the holder: it reserves the group
    that clears first for it (`_clears`: the output tokens of lockstep progress until the group has a free seat and
    the holder's span contiguous if nothing else were seated there, its requests ending in order of max_tokens -
    n_out; ties to the least loaded, then the lowest index; a `place`-pinned holder reserves its own group). Every
    other request is seated in any other group it fits; in the reserved group only at a placement (a fitting free
    range's start, then its top) after which that clearance, with the request counted as ending its output plus its
    streamed import's iterations x (k + 1) tokens later (`_margin`), is no later than before. The holder is scanned
    first on every pass and seated as soon as it fits anywhere; its seat or cancel ends the reservation. With no free
    seat anywhere the scan stops (the order is kept). Every input is scheduler state, so every rank decides alike.
    Bound: let C be the holder's predicted clearance (tokens) at its reservation. A seat in the reserved group never
    moves it later: the request sits outside the room the holder needs, or it ends (output and import) within C
    tokens; every imported request commits >= 1 token per iteration. So the holder is seated within C iterations of
    its reservation, plus the iterations its group's imports queue behind one another (one piece per group per
    iteration) and the imports still running at the reservation. Where the model is exact (every live request the
    same tokens per iteration, instant imports), within C tokens of progress (tests/test_pd_admit.py).
  Telemetry (`stats.admit`, the frontend's /state replicas[].admit; decode iterations as the clock): the iterations at
  which a pass found a request that fits nowhere while a seat was free (FIFO's convoy condition), the requests seated
  past such a request (and of them in the reserved group), the reservations (and the holders seated in their group),
  every request's queue wait (pd_import to seat) and the holders' waits (reservation to seat), n / p50 / p90 / max.
- A seat is taken only with nothing in flight on the pool (no plan handed out and not yet applied): a pipelined
  iteration may still run a finished request's (zombie) rows on its slot's KDA ring and its old pages, which the import
  must not race. So `plan_spec_next` / `plan_next` return None (the loop drains, as for a prefill in a colocated
  replica) while the queue's head could be seated, and the seat happens at the next apply_* with nothing in flight.
  Stage 3 (`stream`, the streamed import: pd_xfer.RankXfer.stream): a seat is taken whenever it fits, in flight or
  not; the import's scatters are launched after every iteration launched so far (executions retire in order, so the
  zombie rows run first), and the seated request is in no plan until `imported`. Only its join drains.
- The seated request holds its slot and extent but stays out of every plan until its state is in: `load(seq)` (the
  worker's synchronous import) runs at the seat; without it the caller imports each `take_seated()` seat and calls
  `imported(rid)` (or the event ("pd_imported", rid)).
- An imported request's first MTP iteration is a fresh one: with the prompt-tail pair (c - 1 = L - 2, y = prompt[L -
  2], drafts prompt[L - 1]; the colocated first-token path), else its row at n (y = handoff.last). So the pipelined
  loop also drains while an imported request is not in the iteration in flight. Without MTP the first decode step
  feeds handoff.last at position n.
- Finish and cancel (also while queued or seated) free the slot and pages at once, as colocated.
- Verify rows follow the fullest group's LIVE request count (plan 13's simulator rule), not its highest occupied slot:
  `_pack` puts a fresh iteration's live requests of each group in blocks 0 .. n - 1 (slot order; a block's request slot,
  KDA ring and arena base are plan data, engine/spec.py) and keeps every request in its block through a pipelined run
  (the device feeds row r of an iteration from row r of the one before); when packing would take a smaller row bucket
  than the blocks kept (a finished request's hole), `plan_spec_next` returns None (`stats.repack_drains`) and the next
  launch is fresh and packed. Colocated replicas keep ReplicaScheduler's positional blocks (block i = slot i + 1).

Reports (`take_reports`, the pool leader's link messages, before its "tok" / "freed"; recorded while `record`):
("pd_ready", [handoff tuples]), ("pd_exported", [(rid, ok)]) on the prefill pool; ("pd_seated", [(rid, group)]),
("pd_imported", [rid]) on the decode pool.
"""

from __future__ import annotations

import bisect
import dataclasses
from collections import deque
from typing import NamedTuple, Sequence

from .scheduler import ARENA_PAGE, ReplicaScheduler, Seq, UnwarmedShape, arena_span

ADMIT_RULES = ("fifo", "backfill")  # the decode-only admission's rules (Profile.decode_admit; module docstring)
# plan 41: the margin of a request seated in the holder's group is its streamed import's iterations (pd_xfer.RankXfer.
# import_pieces: its most loaded rank's pages in GATHER_PAGES-page pieces, plus the tail's issue and the last landing;
# on a CP-striped arena rank t holds every cp-th page) x the k + 1 tokens every other request may commit meanwhile
IMPORT_PIECE_PAGES = 2  # = pd_xfer.GATHER_PAGES
IMPORT_EXTRA_PIECES = 2
WAIT_SAMPLES = 4096  # the telemetry's waits: the last 4096 of each kind (as pd_router's latency samples)


class Handoff(NamedTuple):
    """A prefilled request leaving the prefill pool (what the decode pool seats; a tuple on the link)."""

    rid: int
    group: int  # its prefill DP group (the decode admission's NUMA preference)
    slot: int  # its request slot there (KDA slot kslot(slot, 0) holds the state after n positions)
    base: int  # its extent's logical arena offset there (a whole CP stripe: rank t holds pages t, t + cp, ...)
    n: int  # positions prefilled (L - 2 with the prompt-tail pair, else L - 1; L for a one-token prompt)
    n_out: int  # tokens generated already (1: a one-token prompt's prefill head output), else 0
    last: int  # the token after n the first decode row feeds (no prompt-tail pair): prompt[-1], or token 1
    tail: bool  # the first decode iteration verifies the prompt-tail pair (prompt[L - 2], prompt[L - 1])
    cached: int  # the reuse point its prefill started from (usage cached_tokens)


class GroupView(NamedTuple):
    """A decode group that can seat the request at hand (a free request slot, arena room): `pick_group`'s input."""

    group: int
    load: int  # its requests: decoding, or seated with their state on the way
    near: bool  # on the request's prefill group's NUMA node (pd_roles.near_groups)
    depths: tuple[int, ...]  # each of its requests' context length (prompt + tokens out)


def pick_group(n: int, views: Sequence[GroupView]) -> int:
    """The decode-only admission's DP group for a request prefilled to n, among `views` (non-empty): the least loaded,
    on a tie a group on the prefill group's NUMA node, then the lowest index. Pure, and the only place the choice is
    made (plan 16's depth-spreading admission replaces it; the simulator can call it as is)."""
    return min(views, key=lambda v: (v.load, not v.near, v.group)).group


class Reservation(NamedTuple):
    """The backfill rule's reservation (DecodeScheduler, admit "backfill")."""

    rid: int  # its holder: the oldest queued request that fits no group while a seat is free
    group: int  # the group that clears first for it (`DecodeScheduler._clears`)
    need: int  # the holder's arena span
    at: int  # decode iterations applied when it was made (the holder-wait telemetry)


def pool_options(role: str | None, prof) -> dict:
    """A pool scheduler's own options from its engine profile (worker.serve): the decode pool's admission rule, the
    prefill pool's threaded host tier (glm-agentx-uc-c64 plan 10)."""
    if role == "prefill" and prof.host_threads:
        return {"host_waves": True}
    return {"admit": prof.decode_admit} if role == "decode" else {}


FILL_WAVE_CHUNKS = 10  # c64 plan 10: host chunks per fill wave (prefix_cache.HOST_PAGES 2: 20 pages per rank, 0.5 GiB)


def fill_waves(ops: list, kda_slot: int) -> list[tuple]:
    """c64 plan 10: a host hit's ops (prefix_cache: its "fill"s, then its "fill_snap") as waves [(((chunk, logical pages),
    ...), KDA slot or None)]: FILL_WAVE_CHUNKS chunks each, the KDA state in the last. The number of waves depends on the
    reused length alone."""
    assert ops and ops[-1][0] == "fill_snap" and all(op[0] == "fill" for op in ops[:-1]), ops
    ch = [(op[2], op[3]) for op in ops[:-1]]
    parts = [tuple(ch[i:i + FILL_WAVE_CHUNKS]) for i in range(0, len(ch), FILL_WAVE_CHUNKS)]
    return [(p, kda_slot if i == len(parts) - 1 else None) for i, p in enumerate(parts)]


class _Fill:
    """c64 plan 10: one admitted host hit whose reload has not landed."""

    __slots__ = ("rid", "group", "waves", "issued", "flying")

    def __init__(self, rid: int, group: int, waves: list):
        self.rid, self.group, self.waves = rid, group, waves
        self.issued, self.flying = 0, False  # waves issued so far; the last of them not landed yet


def _cut(space: list, lo: int, hi: int) -> list:
    """Free ranges `space` without [lo, hi) (a placement inside one of them)."""
    out = []
    for a, b in space:
        if a < hi and lo < b:
            if a < lo:
                out.append([a, lo])
            if hi < b:
                out.append([hi, b])
        else:
            out.append([a, b])
    return out


def _merged(space: list) -> list:
    """Free ranges sorted, adjacent ones merged (ReplicaScheduler._release's)."""
    space = sorted(space)
    out = [list(space[0])]
    for lo, hi in space[1:]:
        if lo == out[-1][1]:
            out[-1][1] = hi
        else:
            out.append([lo, hi])
    return out


class _Waits:
    """The last WAIT_SAMPLES waits (decode iterations), kept sorted: n, p50, p90 and max as pd_router's samples."""

    def __init__(self):
        self.order: deque[int] = deque()
        self.sorted: list[int] = []

    def add(self, w: int) -> dict:
        self.order.append(w)
        bisect.insort(self.sorted, w)
        if len(self.order) > WAIT_SAMPLES:
            del self.sorted[bisect.bisect_left(self.sorted, self.order.popleft())]
        s, n = self.sorted, len(self.sorted)
        return dict(n=n, p50=s[n // 2], p90=s[min(n - 1, int(0.9 * n))], max=s[-1])


class PrefillScheduler(ReplicaScheduler):
    """The prefill pool's scheduler (module docstring). export(seq, xfer, ops) -> None | bool: run ops (None: none),
    then the rank's hand-off of seq's state; False: it streams on until ("pd_export_done", rid). None (the default):
    the caller moves the state (the simulator) and runs `take_ops` itself.

    host_waves (glm-agentx-uc-c64 plan 10; Profile.host_threads): the host tier's copies run on each rank's helper thread
    (host_tier.HostTier) while prefill steps run. A host hit's ops become
      ("fill_open", rid, hid)                 at its admission: the reload takes hold of host entry hid
      ("fill_issue", rid, chunks, kda_slot)   one wave (`fill_waves`): its host -> staging copies start
      ("fill_land", rid)                      the wave's copies joined, its scatters launched
      ("fill_cancel", rid)                    the request was cancelled: the copies joined, nothing scattered
    A step boundary (`plan`) lands each group's wave in flight and issues its next one, one wave in flight per group,
    the group's reloads in admission order. So a w-wave reload issued at step n is prefilled from step n + w: a function
    of scheduler state, the same on every rank and without clocks (a rank whose copy is late blocks in "fill_land"). Until
    then the request is in no plan. When no group has a chunk to run, the boundary itself steps the waves until one has
    (the copies are then waited for, as without host_waves)."""

    role = "prefill"

    def __init__(self, ecfg, eos_ids, *, export=None, host_waves: bool = False, **kw):
        super().__init__(ecfg, eos_ids, **kw)
        self.host_waves = bool(host_waves)
        self.fills: list[deque[_Fill]] = [deque() for _ in range(self.dp)]  # per group, in admission order
        self.filling: dict[int, _Fill] = {}
        if self.host_waves:
            self.stats.fill_waves = self.stats.fill_sync_rounds = self.stats.fill_cancels = 0
        self.mtp = int(getattr(ecfg, "mtp_k", 0) or 0)
        self.export = export
        self.ready: dict[int, Seq] = {}  # rid -> prefilled request waiting for its hand-off (slot and extent held)
        self.record = True  # keep the reports (the worker: the leader only)
        self.prefilled: list[Handoff] = []
        self.exported: list[tuple[int, bool]] = []
        self.stats.handed_off = 0  # prefill-only completions

    # ------------------------------------------------------------------ hooks of ReplicaScheduler
    def _tail_pair(self, s: Seq) -> bool:
        return self.mtp > 0 and len(s.prompt) >= 3  # the deployment's MTP (the decode pool verifies the pair)

    def _need(self, s: Seq) -> int:
        return arena_span(len(s.prompt), 1, self.mtp, self.gran)  # (nothing is written past the prompt here)

    def _decoding(self) -> bool:
        return False  # (the alternation, the coalescing hold and decode priority wait for no decode here)

    def deferring(self) -> bool:
        return False

    def _plan(self):
        if not any(s.pos < s.pre for grp in self.groups for s in grp):
            return None  # prefilled requests wait for their hand-off: no decode step / MTP iteration here
        return super()._plan()

    # ------------------------------------------------------------------ c64 plan 10: the threaded host tier
    def _pending(self, grp: list) -> list:
        return [s for s in grp if s.pos < s.pre and s.rid not in self.filling]

    def _admit_ops(self, s: Seq, ops: list) -> None:
        if not self.host_waves or not ops or ops[0][0] != "fill":
            return super()._admit_ops(s, ops)
        f = self.filling[s.rid] = _Fill(s.rid, s.group, fill_waves(ops, self.e.kslot(s.slot, 0)))
        self.fills[s.group].append(f)
        self.ops[s.group].append(("fill_open", s.rid, ops[0][1]))

    def _fill_round(self) -> None:
        """Every group: land its wave in flight (a reload's last one makes its request pickable), issue its next."""
        for g, q in enumerate(self.fills):
            if q and q[0].flying:
                f = q[0]
                self.ops[g].append(("fill_land", f.rid))
                f.flying = False
                if f.issued == len(f.waves):
                    q.popleft()
                    del self.filling[f.rid]
            if q:
                f = q[0]
                self.ops[g].append(("fill_issue", f.rid) + f.waves[f.issued])
                f.issued += 1
                f.flying = True
                self.stats.fill_waves += 1

    def plan(self):
        if self.filling:
            self._fill_round()
            while self.filling and not any(self._pending(grp) for grp in self.groups):
                self.stats.fill_sync_rounds += 1
                self._fill_round()
        return super().plan()

    def _admit(self) -> None:
        super()._admit()
        for grp in self.groups:  # after every step / event batch: the requests whose prefill is now done
            for s in grp:
                if s.pos >= s.pre and not s.done and s.rid not in self.ready:
                    self._prefilled(s)

    def _cancel(self, rid: int) -> None:
        s = self.ready.get(rid)
        if s is not None and getattr(s, "exporting", False):
            s.cancelled = True  # (its export still reads the slot: completed at its "pd_export_done")
            return
        self.ready.pop(rid, None)
        f = self.filling.pop(rid, None)
        if f is not None:  # (before anything that reuses its extent or slot is queued)
            self.fills[f.group].remove(f)
            self.ops[f.group].append(("fill_cancel", rid))
            self.stats.fill_cancels += 1
        super()._cancel(rid)

    # ------------------------------------------------------------------ the hand-off
    def _prefilled(self, s: Seq) -> None:
        self.ready[s.rid] = s
        if self.record:
            self.prefilled.append(Handoff(s.rid, s.group, s.slot, s.base, s.pre, s.n_out,
                                          s.last if s.n_out else s.prompt[-1], bool(s.tail), s.cached))

    def take_prefilled(self) -> list[Handoff]:
        """The requests prefilled since the last call (each once), in order."""
        out, self.prefilled = self.prefilled, []
        return out

    def handed_off(self, rid: int) -> bool:
        """The prefill-only completion of a prefilled request: its slot is freed and its extent goes back to the prefix
        cache (the reusable prefix stays). False if rid is not a prefilled request (cancelled meanwhile)."""
        s = self.ready.pop(rid, None)
        if s is None:
            return False
        s.done = True
        del self.by_rid[rid]
        self.groups[s.group].remove(s)
        self.free[s.group].append(s.slot)
        self._release(s)
        self.stats.handed_off += 1
        self._admit()
        return True

    def apply_events(self, events) -> list[int]:
        """ReplicaScheduler's events, and ("pd_export", rid, xfer) / ("pd_export_done", rid) in event order."""
        freed, rest = [], []
        for ev in events:
            if ev[0] not in ("pd_export", "pd_export_done"):
                rest.append(ev)
                continue
            if rest:
                freed += super().apply_events(rest)
                rest = []
            rid, s = ev[1], self.ready.get(ev[1])
            if ev[0] == "pd_export" and s is not None and self.export is not None:
                if self.export(s, ev[2] if len(ev) > 2 else None, self.take_ops()) is False:
                    s.exporting = True
                    continue
            if s is not None and getattr(s, "cancelled", False):
                self.stats.cancelled += 1  # (its cancel was reported "freed" already)
            ok = self.handed_off(rid)
            if self.record:
                self.exported.append((rid, ok))
        return freed + super().apply_events(rest)

    def take_reports(self) -> list[tuple]:
        out = []
        if self.prefilled:
            out.append(("pd_ready", [tuple(h) for h in self.take_prefilled()]))
        if self.exported:
            out.append(("pd_exported", self.exported))
            self.exported = []
        return out


class DecodeScheduler(ReplicaScheduler):
    """The decode pool's scheduler (module docstring). near(prefill group) -> the decode groups on its NUMA node (the
    admission's tie preference; None: none). load(seq): the rank's synchronous import of a seated request's state
    (the worker's; None: the caller imports `take_seated()` and calls `imported`, as the simulator). admit: which
    queued request is seated next, "fifo" | "backfill" (Profile.decode_admit, `pool_options`)."""

    role = "decode"

    def __init__(self, ecfg, eos_ids, *, near=None, load=None, admit: str = "fifo", **kw):
        assert kw.get("prefix") is None, "the decode pool holds no prefix cache (it lives on the prefill pool)"
        if admit not in ADMIT_RULES:
            raise ValueError(f"decode admission {admit!r}: one of {', '.join(ADMIT_RULES)}")
        kw["continuous"] = True
        super().__init__(ecfg, eos_ids, **kw)
        assert self.arena, "the decode pool imports into the token arena (EngineConfig.arena_tokens)"
        self.near, self.load = near, load
        self.admit = admit
        self.mtp = int(getattr(ecfg, "mtp_k", 0) or 0)
        self.resv: Reservation | None = None  # "backfill": the holder's reservation
        self.queued_at: dict[int, int] = {}  # rid -> decode iterations applied when it was queued (telemetry)
        self.waits = {"queue_wait_iters": _Waits(), "holder_wait_iters": _Waits()}
        self.blocked_at = -1  # the last iteration counted in stats.admit["blocked_iters"]
        self.stats.admit = dict(rule=admit, blocked_iters=0, bypass=0, bypass_resv=0, resv=0, resv_kept=0,
                                queue_wait_iters={}, holder_wait_iters={})
        self.stream = False  # stage 3: seats taken with an iteration in flight (the streamed import)
        self.inflight = 0  # plans handed out and not yet applied (a seat waits for 0 unless `stream`)
        self.seating: dict[int, Seq] = {}  # rid -> seated, state not yet in (slot and pages held, in no plan)
        self.record = True
        self.seated: list[tuple[int, int]] = []  # (rid, group) per seat, for the reports
        self.seats: list[tuple] = []  # (rid, group, slot, base, n) per seat without `load`, for `take_seated`
        self.imports: list[int] = []
        self.stats.imported = 0
        self.stats.import_drains = 0  # pipelined iterations not launched so that a request could be seated / join
        self.stats.repack_drains = 0  # pipelined iterations not launched so that the next one is packed smaller

    # ------------------------------------------------------------------ decode-only admission
    def submit_import(self, h, prompt, max_tokens: int, ignore_eos: bool, xfer=None, place=None) -> None:
        """Queue a handed-off request (h: a `Handoff` or its tuple), prefilled to h.n (place: the decode group it must
        run in, GLM_DEBUG_PLACE's; None: any)."""
        h = Handoff(*h)
        assert h.rid not in self.by_rid, h.rid
        assert 1 <= h.n <= len(prompt) and (not h.tail or h.n == len(prompt) - 2), (h, len(prompt))
        s = Seq(h.rid, list(prompt), int(max_tokens), bool(ignore_eos))
        s.pre = s.pos = h.n
        s.n_out, s.last, s.tail, s.cached = h.n_out, h.last, h.tail, h.cached
        s.handoff, s.xfer, s.place = h, xfer, place  # (the import reads both)
        self.by_rid[h.rid] = s
        self.waiting.append(s)
        self.queued_at[h.rid] = self.stats.steps_decode

    def _load(self, g: int) -> int:
        return len(self.groups[g]) + sum(1 for s in self.seating.values() if s.group == g)

    def _depths(self, g: int) -> tuple[int, ...]:
        return tuple(len(s.prompt) + s.n_out for s in self.groups[g]) + tuple(
            len(s.prompt) + s.n_out for s in self.seating.values() if s.group == g)

    def _seat_free(self, g: int) -> bool:
        return bool(self.free[g]) and self._load(g) < self.max_rows

    def _room(self, s: Seq, need: int) -> dict[int, int]:
        """The groups s can take now -> its base there (a contiguous first fit), in group order."""
        room = {}
        for g in range(self.dp):
            if self._seat_free(g) and (s.place is None or g == s.place):
                base = self._fit(g, need)
                if base is not None:
                    room[g] = base
        return room

    def _seatable(self) -> bool:
        if self.admit == "backfill":
            return self._admit_backfill(dry=True)
        return bool(self.waiting) and bool(self._room(self.waiting[0], self._need(self.waiting[0])))

    def _admit(self) -> None:
        if self.inflight and not self.stream:
            return  # (an iteration in flight may still touch a freed slot's KDA ring / pages: seat after it)
        if self.admit == "backfill":
            self._admit_backfill()
            return
        placed = 0
        while self.waiting:
            s = self.waiting[0]
            need = self._need(s)
            room = self._room(s, need)
            if not room:
                if any(self._seat_free(g) for g in range(self.dp)):
                    self._blocked()
                break  # FIFO: the head waits for a seat / pages (a long request is never overtaken forever)
            g = self._pick(s, room)
            self._seat(0, s, g, room[g], need)
            placed += 1
        if placed:
            self.stats.waves += 1
            self.stats.wave_rows_total += placed

    def _admit_backfill(self, dry: bool = False) -> bool:
        """The "backfill" rule's pass (module docstring) -> whether it seated a request. dry (`_seatable`): whether it
        would seat one now, nothing changed."""
        resv, placed, i, ad = self.resv, 0, 0, self.stats.admit
        clear = None  # the holder's clearance in its group (this pass's, until a seat there)
        while i < len(self.waiting):
            s = self.waiting[i]
            need = self._need(s)
            room = self._room(s, need)
            if resv is not None and resv.rid != s.rid and resv.group in room:  # the holder's group: no delay
                if clear is None:
                    clear = self._clears(resv.group, resv.need)
                base = self._no_delay(s, need, resv, clear)
                if base is None:
                    del room[resv.group]
                else:
                    room[resv.group] = base
            if not room:
                if not any(self._seat_free(g) for g in range(self.dp)):
                    break  # no free seat anywhere: nothing can be seated now
                if resv is None:  # the oldest request that fits nowhere reserves the group that clears first for it
                    gs = [s.place] if s.place is not None else range(self.dp)
                    resv = Reservation(s.rid, min(gs, key=lambda k: (self._clears(k, need), self._load(k), k)), need,
                                       self.stats.steps_decode)
                    clear = None
                    if not dry:
                        self.resv = resv
                        ad["resv"] += 1
                if not dry:
                    self._blocked()
                i += 1
                continue
            if dry:
                return True
            g = self._pick(s, room)
            self._seat(i, s, g, room[g], need)
            placed += 1
            if resv is not None and g == resv.group:
                clear = None
            if resv is not None and resv.rid == s.rid:  # the holder: seated as soon as it fits anywhere
                ad["resv_kept"] += g == resv.group
                ad["holder_wait_iters"] = self.waits["holder_wait_iters"].add(self.stats.steps_decode - resv.at)
                resv = self.resv = None
                clear = None
            elif i:  # seated past an older request that fits nowhere (the reservation's holder)
                ad["bypass"] += 1
                ad["bypass_resv"] += resv is not None and g == resv.group
        if placed:
            self.stats.waves += 1
            self.stats.wave_rows_total += placed
        return bool(placed)

    def _pick(self, s: Seq, room) -> int:
        near = (self.near(s.handoff.group) if self.near is not None else None) or ()
        return pick_group(s.pos, [GroupView(k, self._load(k), k in near, self._depths(k)) for k in room])

    def _seat(self, i: int, s: Seq, g: int, base: int, need: int) -> None:
        """Seat waiting[i] = s in group g at arena offset base, lowest slot first."""
        del self.waiting[i]
        self.free[g].sort()  # lowest slot first (the verify blocks are packed by live count: `_pack`)
        s.group, s.slot = g, self.free[g].pop(0)
        s.base = base
        self._take(g, base, need)
        s.alloc = need
        self.seating[s.rid] = s
        now = self.stats.steps_decode
        self.stats.admit["queue_wait_iters"] = self.waits["queue_wait_iters"].add(now - self.queued_at.pop(s.rid, now))
        if self.record:
            self.seated.append((s.rid, g))
        if self.on_admit is not None:
            self.on_admit(g, s.slot, s.prompt, s.pos)
        if self.load is None:
            self.seats.append((s.rid, g, s.slot, s.base, s.pos))
        else:
            self.load(s)
            self.imported(s.rid)

    def _blocked(self) -> None:
        """Telemetry: a pass found a request that fits nowhere while a seat was free (once per decode iteration)."""
        if self.blocked_at != self.stats.steps_decode:
            self.blocked_at = self.stats.steps_decode
            self.stats.admit["blocked_iters"] += 1

    # ------------------------------------------------------------------ plan 41: the backfill rule's model
    @staticmethod
    def _left(s: Seq) -> int:
        """Output tokens s may still write (exact under ignore_eos, an upper bound otherwise)."""
        return max(0, s.max_tokens - s.n_out)

    def _margin(self, s: Seq) -> int:
        """The tokens every other request may commit while s's streamed import runs (module docstring)."""
        pages = -(-s.pre // ARENA_PAGE)  # its logical pages
        rank = -(-pages // self.cp)  # the most loaded rank's
        return (-(-rank // IMPORT_PIECE_PAGES) + IMPORT_EXTRA_PIECES) * (self.mtp + 1)

    def _clears(self, g: int, need: int, extra: tuple | None = None) -> float:
        """Output tokens of lockstep progress until group g has a free request slot and `need` contiguous arena tokens
        if nothing else were seated there: its requests (decoding or seating) end in order of `_left` (ties: arena
        order), each freeing its slot and extent. extra (left, base, alloc): as if one more were seated there. 0: room
        now; inf: never."""
        reqs = [(self._left(x), x.base, x.alloc) for x in self.groups[g]]
        reqs += [(self._left(x), x.base, x.alloc) for x in self.seating.values() if x.group == g]
        space, slots = [list(r) for r in self.space[g]], len(self.free[g])
        if extra is not None:
            space = _cut(space, extra[1], extra[1] + extra[2])
            reqs.append(tuple(extra))
            slots -= 1
        reqs.sort()
        load = len(reqs)
        if slots > 0 and load < self.max_rows and any(hi - lo >= need for lo, hi in space):
            return 0.0
        for left, base, alloc in reqs:
            space = _merged(space + [[base, base + alloc]])
            slots += 1
            load -= 1
            if slots > 0 and load < self.max_rows and any(hi - lo >= need for lo, hi in space):
                return float(left)
        return float("inf")

    def _no_delay(self, s: Seq, need: int, resv: Reservation, now: float) -> int | None:
        """s's first placement in the holder's group (each fitting free range's start, then its top) after which the
        holder's clearance there, `now`, is no later, or None."""
        g = resv.group
        left = self._left(s) + self._margin(s)
        if left <= now:  # it ends first: no placement moves the clearance (so the first, the first fit)
            return self._fit(g, need)
        for lo, hi in self.space[g]:
            if hi - lo < need:
                continue
            for base in (lo, hi - need) if hi - need != lo else (lo,):
                if self._clears(g, resv.need, (left, base, need)) <= now:
                    return base
        return None

    def take_seated(self) -> list[tuple]:
        """(rid, group, slot, base, n) of the requests seated since the last call (without a `load` callback): import
        each into (group, slot)'s KDA slot kslot(slot, 0) and its pages from base, then `imported(rid)`."""
        out, self.seats = self.seats, []
        return out

    def imported(self, rid: int) -> bool:
        """A seated request's state is in: it joins the next fresh iteration. False if it is not seated (cancelled)."""
        s = self.seating.pop(rid, None)
        if s is None:
            return False
        self.groups[s.group].append(s)
        self.stats.imported += 1
        if self.record:
            self.imports.append(rid)
        return True

    def _cancel(self, rid: int) -> None:
        if self.resv is not None and self.resv.rid == rid:
            self.resv = None  # (the holder's cancel ends its reservation; the next pass may make another)
        self.queued_at.pop(rid, None)
        s = self.seating.pop(rid, None)
        if s is None:
            return super()._cancel(rid)
        del self.by_rid[rid]
        self.stats.cancelled += 1
        s.done = True
        self.free[s.group].append(s.slot)
        self._release(s)

    def apply_events(self, events) -> list[int]:
        """ReplicaScheduler's cancel, and ("pd_import", rid, prompt, max_tokens, ignore_eos, handoff, xfer[, place]) /
        ("pd_imported", rid), in event order (no "add": nothing prefills here)."""
        freed, rest = [], []
        for ev in events:
            if ev[0] == "add":
                raise ValueError("the decode pool takes handed-off requests (pd_import), not adds")
            if ev[0] not in ("pd_import", "pd_imported"):
                rest.append(ev)
                continue
            if rest:
                freed += super().apply_events(rest)
                rest = []
            if ev[0] == "pd_import":
                self.submit_import(ev[5], ev[2], ev[3], ev[4], ev[6] if len(ev) > 6 else None,
                                   ev[7] if len(ev) > 7 else None)
            else:
                self.imported(ev[1])
        return freed + super().apply_events(rest)

    # ------------------------------------------------------------------ the step loop
    def _drain(self, seqs) -> bool:
        """The pipelined step must not be launched: an imported request is not in it (it joins a fresh launch), or a
        queued request could be seated (the admission rule's: a seat waits for nothing in flight)."""
        cont = {id(s) for s in seqs if s is not None}
        if (not self.stream and self._seatable()) or any(id(s) not in cont and not s.done for grp in self.groups
                                                         for s in grp):
            self.stats.import_drains += 1
            return True
        return False

    def plan(self):
        p = super().plan()
        self.inflight += p is not None
        return p

    def plan_spec_next(self, prev):
        if prev.kind == "spec" and (self._drain([s for row in prev.seqs for s in row]) or self._repack(prev)):
            return None
        p = super().plan_spec_next(prev)
        self.inflight += p is not None
        return p

    def plan_next(self, plan):
        if plan.kind == "decode" and self._drain([s for grp in plan.seqs for s in grp]):
            return None
        p = super().plan_next(plan)
        self.inflight += p is not None
        return p

    def apply_spec(self, plan, info):
        self.inflight -= 1
        return super().apply_spec(plan, info)

    # ------------------------------------------------------------------ verify rows by live count
    BLOCK_KEYS = ("live", "slots", "base", "kall", "a_in", "use", "tail", "cont", "fresh")  # plan.spec's per-block

    def _dead(self, key: str):
        """A dead block's value of plan.spec[key] (ReplicaScheduler._plan_spec's for an empty block)."""
        return {"live": 0, "slots": 0, "base": 0, "kall": self.kall(0), "a_in": 0, "use": int(self.syn is not None),
                "tail": 0, "cont": 0, "fresh": (0,) * (self.k + 3)}[key]

    def _plan_spec(self, prev):
        plan = super()._plan_spec(prev)
        return None if plan is None else self._pack(plan, prev)

    def _pack(self, plan, prev):
        """ReplicaScheduler's spec plan (block i = slot i + 1) with each group's requests in packed blocks (module
        docstring): fresh (prev None): the live requests in blocks 0 .. n - 1 in slot order; pipelined: each in its
        block of prev, trailing dead blocks dropped. The row bucket follows the fullest group's block count."""
        N = self.k + 1
        P0 = plan.shape[1] // N
        idx = []
        for g, row in enumerate(plan.seqs):
            at = {id(s): i for i, s in enumerate(row) if s is not None}
            if prev is None:
                b = sorted(at.values())
            else:
                b = [None if s is None else at.pop(id(s), None) for s in prev.seqs[g]]
                assert not at, ("a pipelined iteration's request is not in the one before", g)
                while b and b[-1] is None:
                    b.pop()
            idx.append(b)
        if all(b == list(range(len(b))) for b in idx):
            return plan  # (already packed: no hole below a live block)
        n = max(len(b) for b in idx)
        P = self.e.bucket(tuple(r // N for r in self.e.spec_rows), n)
        sp = dict(plan.spec)
        for key, v in plan.spec.items():
            if key in self.BLOCK_KEYS and v is not None:
                dead = self._dead(key)
                sp[key] = [tuple(v[g][i] if i is not None else dead for i in b) + (dead,) * (P - len(b))
                           for g, b in enumerate(idx)]
            else:  # (a new per-block field must be packed too: give it a dead value in `_dead`)
                assert not (isinstance(v, list) and len(v) == self.dp and all(isinstance(t, tuple) and len(t) == P0
                                                                              for t in v)), ("unpacked field", key)
        seqs = [[None if i is None else plan.seqs[g][i] for i in b] + [None] * (P - len(b)) for g, b in enumerate(idx)]
        solo = n == 1 and N * P == getattr(self.e, "spec_solo_rows", 0)
        shape = ("spec", N * P, plan.shape[2]) + (("solo",) if solo else ())
        if self.warmed is not None and shape not in self.warmed:
            self.stats.unwarmed_shapes += 1
            if self.strict:
                raise UnwarmedShape(shape)
        return dataclasses.replace(plan, seqs=seqs, shape=shape, spec=sp)

    def _repack(self, prev) -> bool:
        """The requests the pipelined iteration after prev keeps (ReplicaScheduler._plan_spec's rule) would take a
        smaller row bucket packed than in their blocks of prev: do not pipeline (the next launch is fresh, packed)."""
        N = self.k + 1
        keep = live = 0
        for g, row in enumerate(prev.seqs):
            mine = {id(s) for s in self.groups[g]}
            b = [i for i, s in enumerate(row) if s is not None and id(s) in mine and not s.done and s.pos >= s.pre
                 and s.n_out + 1 < s.max_tokens]
            if b:
                keep, live = max(keep, b[-1] + 1), max(live, len(b))
        buckets = tuple(r // N for r in self.e.spec_rows)
        if live and self.e.bucket(buckets, live) < self.e.bucket(buckets, keep):
            self.stats.repack_drains += 1
            return True
        return False

    def apply_tokens(self, plan, ids):
        self.inflight -= 1
        return super().apply_tokens(plan, ids)

    def take_reports(self) -> list[tuple]:
        out = []
        if self.seated:
            out.append(("pd_seated", self.seated))
            self.seated = []
        if self.imports:
            out.append(("pd_imported", self.imports))
            self.imports = []
        return out


def scheduler_class(role: str | None):
    """The scheduler of a pool role (None: a colocated replica's)."""
    return {None: ReplicaScheduler, "prefill": PrefillScheduler, "decode": DecodeScheduler}[role]
