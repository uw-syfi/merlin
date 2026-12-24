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
  prefilled to n = handoff.n. The decode-only admission (FIFO: a head that fits nowhere holds the queue) seats it at
  position n, lowest slot first, in a DP group with a free request slot (the row-bucket rule as its inputs: `max_rows`
  requests per group, the profile's rows_per_group, and the verify-capable slots of ecfg.spec_rows at k + 1 rows each:
  plan 11's (16, 24, 32) with 8 seats) and arena room for its whole span (`arena_span(L, max_tokens, k)`). WHICH group
  is one pure function, `pick_group` (plan 16's hook): the least loaded, on a tie the groups `near` its prefill group
  (NUMA: pd_roles.near_groups), then the lowest index.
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

import dataclasses
from typing import NamedTuple, Sequence

from .scheduler import ReplicaScheduler, Seq, UnwarmedShape, arena_span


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


class PrefillScheduler(ReplicaScheduler):
    """The prefill pool's scheduler (module docstring). export(seq, xfer, ops) -> None | bool: run ops (None: none),
    then the rank's hand-off of seq's state; False: it streams on until ("pd_export_done", rid). None (the default):
    the caller moves the state (the simulator) and runs `take_ops` itself."""

    role = "prefill"

    def __init__(self, ecfg, eos_ids, *, export=None, **kw):
        super().__init__(ecfg, eos_ids, **kw)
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
    (the worker's; None: the caller imports `take_seated()` and calls `imported`, as the simulator)."""

    role = "decode"

    def __init__(self, ecfg, eos_ids, *, near=None, load=None, **kw):
        assert kw.get("prefix") is None, "the decode pool holds no prefix cache (it lives on the prefill pool)"
        kw["continuous"] = True
        super().__init__(ecfg, eos_ids, **kw)
        assert self.arena, "the decode pool imports into the token arena (EngineConfig.arena_tokens)"
        self.near, self.load = near, load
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

    def _load(self, g: int) -> int:
        return len(self.groups[g]) + sum(1 for s in self.seating.values() if s.group == g)

    def _depths(self, g: int) -> tuple[int, ...]:
        return tuple(len(s.prompt) + s.n_out for s in self.groups[g]) + tuple(
            len(s.prompt) + s.n_out for s in self.seating.values() if s.group == g)

    def _room(self, s: Seq, need: int) -> list[int]:
        return [g for g in range(self.dp) if self.free[g] and self._load(g) < self.max_rows
                and (s.place is None or g == s.place) and self._fit(g, need) is not None]

    def _seatable(self) -> bool:
        return bool(self.waiting) and bool(self._room(self.waiting[0], self._need(self.waiting[0])))

    def _admit(self) -> None:
        if self.inflight and not self.stream:
            return  # (an iteration in flight may still touch a freed slot's KDA ring / pages: seat after it)
        placed = 0
        while self.waiting:
            s = self.waiting[0]
            need = self._need(s)
            room = self._room(s, need)
            if not room:
                break  # FIFO: the head waits for a seat / pages (a long request is never overtaken forever)
            near = (self.near(s.handoff.group) if self.near is not None else None) or ()
            g = pick_group(s.pos, [GroupView(k, self._load(k), k in near, self._depths(k)) for k in room])
            self.waiting.popleft()
            self.free[g].sort()  # lowest slot first (the verify blocks are packed by live count: `_pack`)
            s.group, s.slot = g, self.free[g].pop(0)
            s.base = self._fit(g, need)
            self._take(g, s.base, need)
            s.alloc = need
            self.seating[s.rid] = s
            placed += 1
            if self.record:
                self.seated.append((s.rid, g))
            if self.on_admit is not None:
                self.on_admit(g, s.slot, s.prompt, s.pos)
            if self.load is None:
                self.seats.append((s.rid, g, s.slot, s.base, s.pos))
            else:
                self.load(s)
                self.imported(s.rid)
        if placed:
            self.stats.waves += 1
            self.stats.wave_rows_total += placed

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
        """The pipelined step must not be launched: an imported request is not in it (it joins a fresh launch), or the
        queue's head could be seated (a seat waits for nothing in flight)."""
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
