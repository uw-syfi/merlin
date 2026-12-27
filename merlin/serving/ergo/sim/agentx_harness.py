"""The agentx-harness (1.0.13) around one Ergo engine on the virtual clock: copied from glm5_flash/sim/agentx_harness.py
(models do not import each other) and cut down to one replica, no routing.

Mechanics (`agentx_corpus` rebuilds the trees):
  lanes      `lanes` lanes; lane i snapshots trace i at its seeded t*; a lane whose tree (root and every child stream)
             has drained recycles into the next trace of the sequential sampler from turn 0, with a new cache-bust marker.
  primers    every stream live at t* re-sends its last turn before t* (max_tokens 1), spread so every lane's t* lands at
             once (leads capped at the 10 s system idle cap).
  warm-up    when every primer is back: each lane replays its tree with zero delays and max_tokens 1 until each has sent
             `warmup_per_lane` requests (later turns are held for the handoff); then everything drains.
  handoff    held streams resume at their recorded offset from the tree's replay origin, less the phase-wide minimum,
             capped by the 300 s trace idle cap.
  window     recorded end-to-start delays; a branch recorded as starting while its spawning turn ran is sent with that
             turn, any other after it completes; joins; the cross-stream frontier; the 10 s system idle cap; no sends
             after the window, and requests unfinished at window + grace are cut.
On j1048 (C32) and j1049 (C1) this reproduces the 34 / 1 primers and 354 / 11 warm-up requests exactly.
"""

from __future__ import annotations

import heapq
from typing import Any

from . import agentx_corpus as AC

WINDOW_S, GRACE_S = 3600.0, 30.0
WARMUP_PER_LANE = 10  # the agentx scenario's warmup_requests_per_lane
THINK_CAP_S = 300.0  # the harness's idle cap per tree
SYSTEM_IDLE_CAP_S = 10.0  # the harness's --system-idle-gap-cap-seconds (auto-set by the agentx scenario)
TEMPLATE_BASE, TOKEN_BASE, PAD_BASE = 10, 1000, 1 << 30  # synthetic ids: chat template, corpus blocks, unshared tokens
PRIMER, ACCEL, PROFILE = 0, 1, 2


class _Tree:
    __slots__ = ("tid", "lane", "plan", "origin", "done", "spawned", "inflight", "pending", "blocked")

    def __init__(self, tid: int, lane: int, plan: AC.TracePlan):
        self.tid, self.lane, self.plan = tid, lane, plan
        self.origin = plan.streams[0].turns[0].t  # the replay origin: t* of a snapshot, else the root's first turn
        self.done: set[tuple[int, int]] = set()
        self.spawned: set[int] = set()  # branches spawned in this tree instance
        self.inflight = 0
        self.pending = 0  # scheduled, blocked or held turns
        self.blocked: list[tuple[int, int, float]] = []

    def stream_live(self, sid: int) -> bool:
        b = self.plan.streams[sid].branch
        return b is None or b in self.spawned

    def gates_open(self, sid: int, k: int) -> bool:
        plan = self.plan
        if sid == 0:
            for b in plan.joins.get(k, ()):
                if b in self.spawned and any((s, j) not in self.done for s in plan.branches[b].streams
                                             for j in range(len(plan.streams[s].turns))):
                    return False
        return all(p in self.done or not self.stream_live(p[0]) for p in plan.preds.get((sid, k), ()))


class HarnessReplay:
    """One agentx-harness run (warm-up + window) on the corpus rows. engine: `agentx.ErgoEngine` (clock, idle, submit,
    step -> finished request ids)."""

    def __init__(self, engine: Any, rows: list[dict], *, lanes: int, seed: int = AC.SEED, window_s: float = WINDOW_S,
                 grace_s: float = GRACE_S, warmup_per_lane: int = WARMUP_PER_LANE,
                 frontend: tuple[float, float] = (0.0, 0.0), template_tokens: int = 0):
        self.engine, self.plans = engine, [AC.build_plan(r) for r in rows]
        self.lanes, self.seed, self.window_s, self.grace_s = lanes, seed, window_s, grace_s
        self.quota, self.template_tokens = warmup_per_lane, template_tokens
        self.fe_ms, self.fe_us = frontend  # send -> scheduler: ms, us per prompt token
        self.heap: list[tuple[float, int, int, int, int]] = []  # (due, seq, tree, stream, turn)
        self.deliver: list[tuple[float, int, tuple]] = []  # (due, rid, (ids, max_tokens, salt))
        self.held: list[tuple[_Tree, int, int]] = []
        self.seq = self.rid = self.next_trace = self.handoff_streams = 0
        self.trees: dict[int, _Tree] = {}
        self.lane_tree: list[_Tree | None] = [None] * lanes
        self.meta: dict[int, dict[str, Any]] = {}
        self.phase, self.budget_reached = PRIMER, False
        self.t0: float | None = None
        self.sent_by_lane, self.pad = [0] * lanes, PAD_BASE

    def now(self) -> float:
        return self.engine.clock.now_s

    def push(self, tree: _Tree, sid: int, k: int, due: float) -> None:
        self.seq += 1
        tree.pending += 1
        heapq.heappush(self.heap, (due, self.seq, tree.tid, sid, k))

    def shift(self, by: float, tid: int | None = None) -> None:
        self.heap = [(e[0] - by if tid is None or e[2] == tid else e[0], *e[1:]) for e in self.heap]
        heapq.heapify(self.heap)

    def tree_idle_cap(self, tree: _Tree, now: float) -> None:
        if tree.inflight:
            return
        due = min((e[0] for e in self.heap if e[2] == tree.tid), default=None)
        if due is not None and due - now > THINK_CAP_S:
            self.shift(due - now - THINK_CAP_S, tree.tid)

    def draw(self) -> AC.TracePlan:
        plan = self.plans[self.next_trace % len(self.plans)]
        self.next_trace += 1
        return plan

    def new_tree(self, lane: int, plan: AC.TracePlan) -> _Tree:
        tree = _Tree(len(self.trees) + 1, lane, plan)
        self.trees[tree.tid] = tree
        self.lane_tree[lane] = tree
        return tree

    def prompt(self, tree: _Tree, tr: AC.Turn) -> list[int]:
        # The template's tokens lead (system header, turn markers), so consecutive turns share them.
        ids: list[int] = []
        for h in tr.hashes:
            if len(ids) >= tr.isl:
                break
            b = TOKEN_BASE + h * AC.BLOCK
            ids.extend(range(b, b + AC.BLOCK))
        del ids[tr.isl:]
        if len(ids) < tr.isl:
            n = tr.isl - len(ids)
            ids.extend(range(self.pad, self.pad + n))
            self.pad += n
        return [TEMPLATE_BASE + i for i in range(self.template_tokens)] + (ids or [self.pad])

    def submit(self, tree: _Tree, sid: int, k: int, now: float, *, primer: bool = False) -> None:
        tr = tree.plan.streams[sid].turns[k]
        self.rid += 1
        warm = primer or self.phase != PROFILE
        out = 1 if warm else tr.osl
        ids = self.prompt(tree, tr)
        # The cache-bust marker is one per tree, but flat chains do not have the root's: their first request missed the
        # root's prefix in the runs (j1048: 0 cached of 704k, 645k and 195k), while subagents did share prefixes. Flat
        # chains of one tree share theirs: two chains sent the same 645k prompt at once, and the second one read
        # 644,992 tokens of it from the cache (j1048 and the C32 baseline of the one-hour task).
        salt = ("flat", tree.tid) if tree.plan.streams[sid].kind == "fa" else tree.tid
        fe = (self.fe_ms + self.fe_us * len(ids) * 1e-3) * 1e-3
        heapq.heappush(self.deliver, (now + fe, self.rid, (ids, out, salt)))
        self.meta[self.rid] = {"tree": tree.tid, "sid": sid, "k": k, "len": len(ids), "warm": warm, "primer": primer,
                               "kind": tree.plan.streams[sid].kind, "sent": now}
        if not primer:
            tree.inflight += 1
            if sid == 0:
                self.spawn(tree, k, now, overlap=True)

    def _deliver(self) -> None:
        """The frontend's next request reaches the scheduler."""
        due, rid, (ids, out, salt) = heapq.heappop(self.deliver)
        self.engine.submit(rid, ids, out, arrive_s=due, salt=salt)

    def spawn(self, tree: _Tree, k: int, now: float, *, overlap: bool) -> None:
        """Root turn k's branches: those recorded as starting before the turn ended (`overlap`) when it is sent, each
        child at its recorded offset from the turn's start; the rest when it completes, at their offsets from the branch
        start (branch_orchestrator.on_credit_issued / intercept). The accelerated warm-up zeroes the offsets."""
        plan, accel = tree.plan, self.phase == ACCEL
        turn = plan.streams[0].turns[k]
        for b in plan.spawns.get(k, ()):
            br = plan.branches[b]
            if (br.start < turn.end) != overlap or b in tree.spawned:
                continue
            tree.spawned.add(b)
            for s in br.streams:
                st = plan.streams[s]
                delay = max(0.0, st.turns[0].t - turn.t) if overlap else st.offset_s
                self.push(tree, s, 0, now + (0.0 if accel else delay))

    def dispatch(self, tree: _Tree, sid: int, k: int, now: float) -> None:
        """A turn whose delay has elapsed: gate it, hold it (warm-up quota), drop it (after the window) or send it."""
        if self.phase == PROFILE and now > self.t0 + self.window_s:
            tree.pending -= 1
            return
        if not tree.gates_open(sid, k):
            tree.blocked.append((sid, k, now))
            return
        if self.phase == ACCEL:
            if self.budget_reached or self.sent_by_lane[tree.lane] >= self.quota:
                self.held.append((tree, sid, k))
                return
            self.sent_by_lane[tree.lane] += 1
            if all(n >= self.quota for n in self.sent_by_lane):
                self.budget_reached = True
        tree.pending -= 1
        self.submit(tree, sid, k, now)

    def complete(self, tree: _Tree, sid: int, k: int, now: float) -> None:
        tree.inflight -= 1
        tree.done.add((sid, k))
        plan, accel = tree.plan, self.phase == ACCEL
        if k + 1 < len(plan.streams[sid].turns):
            self.push(tree, sid, k + 1, now + (0.0 if accel else plan.delay_s(sid, k + 1)))
        if sid == 0:
            self.spawn(tree, k, now, overlap=False)
        if tree.blocked:
            waiting, tree.blocked = tree.blocked, []
            for s, j, _ in waiting:
                self.dispatch(tree, s, j, now)
        if tree.inflight == 0 and tree.pending == 0:
            self.recycle(tree.lane, now)
        elif self.phase == PROFILE:
            self.tree_idle_cap(tree, now)

    def recycle(self, lane: int, now: float) -> None:
        if self.phase == PROFILE and now > self.t0 + self.window_s:
            return
        tree = self.new_tree(lane, self.draw())
        self.push(tree, 0, 0, now)

    def snapshot(self, lane: int) -> list[tuple[_Tree, int, int, float]]:
        """Seed lane `lane` at its t*: the tree, its live streams' next turns and their primers' leads."""
        while True:
            plan = self.draw()
            ts = AC.t_star(plan, lane, self.seed)
            nxt = []
            for st in plan.streams:
                nxt.append(next((j for j, tr in enumerate(st.turns) if tr.t >= ts), len(st.turns)))
            root_next = nxt[0] if nxt[0] < len(plan.streams[0].turns) else None
            live_branches = set()
            for b, br in enumerate(plan.branches):
                spawn_t = plan.streams[0].turns[br.spawn_turn].t
                if ts < br.start and (ts < spawn_t or (root_next is not None and root_next <= br.spawn_turn)):
                    continue
                live_branches.add(b)
            states = [(0, root_next)] if root_next is not None else []
            for b in sorted(live_branches):
                for s in plan.branches[b].streams:
                    if nxt[s] < len(plan.streams[s].turns):
                        states.append((s, nxt[s]))
            if not states:
                continue
            tree = self.new_tree(lane, plan)
            tree.origin = ts
            tree.spawned = live_branches
            for st in plan.streams:
                if st.branch is None or st.branch in live_branches:
                    tree.done.update((st.sid, j) for j in range(nxt[st.sid]))
            out = []
            for s, j in states:
                lead = None
                if j > 0:
                    lead = min(ts - plan.streams[s].turns[j - 1].t, SYSTEM_IDLE_CAP_S)
                out.append((tree, s, j, lead))
            return out

    def _primer_key(self, p) -> tuple:
        """Primers sent at once arrive shortest prompt first: the client's encoding delays the longer ones."""
        t, tree, s, j = p
        return (t, tree.plan.streams[s].turns[j].isl)

    def run(self, max_steps: int = 5_000_000) -> None:
        engine = self.engine
        seeds = [st for lane in range(self.lanes) for st in self.snapshot(lane)]
        max_lead = max((st[3] for st in seeds if st[3] is not None), default=0.0)
        primers: list[tuple[float, _Tree, int, int]] = []
        for tree, s, j, lead in seeds:
            if lead is not None:
                primers.append((max_lead - lead, tree, s, j - 1))
        primers.sort(key=self._primer_key)
        primers_left = len(primers)
        t_accel = None
        steps = 0
        if not primers:
            t_accel = 0.0
        while steps < max_steps:
            active = not engine.idle()
            t_step = engine.clock.now_s if active else float("inf")
            if self.phase == PRIMER:
                if primers and primers[0][0] <= t_step:
                    t, tree, s, j = primers.pop(0)
                    self.submit(tree, s, j, t, primer=True)
                    continue
                if t_accel is not None:
                    self.phase = ACCEL
                    for tree, s, j, _ in seeds:
                        self.push(tree, s, j, t_accel)
                    continue
            if self.phase == PROFILE and self.heap and not active and not self.deliver:
                skip = self.heap[0][0] - self.now() - SYSTEM_IDLE_CAP_S
                if skip > 0:
                    self.shift(skip)
            t_arr = self.heap[0][0] if self.heap else float("inf")
            t_del = self.deliver[0][0] if self.deliver else float("inf")
            if t_del < float("inf") and t_del <= min(t_step, t_arr) + 1e-12:
                self._deliver()
                continue
            if self.phase == ACCEL and not active and not self.deliver and (self.budget_reached or not self.heap):
                self.start_window(self.now())
                continue
            if self.t0 is not None and min(t_step, t_arr, t_del) > self.t0 + self.window_s + self.grace_s:
                break
            if t_step == float("inf") and t_arr == float("inf"):
                break
            if self.heap and t_arr <= t_step + 1e-12:
                due, _, tid, s, j = heapq.heappop(self.heap)
                self.dispatch(self.trees[tid], s, j, due)
                continue
            for r_id in engine.step():
                m = self.meta[r_id]
                now = engine.clock.now_s
                if m["primer"]:
                    primers_left -= 1
                    if primers_left == 0:
                        t_accel = self.now()
                    continue
                self.complete(self.trees[m["tree"]], m["sid"], m["k"], now)
            steps += 1
        if self.t0 is None:
            raise RuntimeError("the warm-up did not finish")

    def start_window(self, t0: float) -> None:
        """The warm-up has drained: every held, scheduled or blocked turn resumes at its recorded offset from its tree's
        replay origin (t*, or a recycled root's first turn), less the phase-wide minimum; the 300 s trace idle cap
        bounds the wait (j37: 19 of 26 handed-off main / flat streams of the t* lanes start at exactly 300 s)."""
        self.phase, self.t0 = PROFILE, t0
        todo = [(t, s, j) for t, s, j in self.held]
        for _, _, tid, s, j in self.heap:
            todo.append((self.trees[tid], s, j))
        for tree in self.trees.values():
            todo.extend((tree, s, j) for s, j, _ in tree.blocked)
            tree.blocked = []
        self.heap, self.held = [], []
        for tree, _, _ in todo:
            tree.pending -= 1
        delays = [max(0.0, tree.plan.streams[s].turns[j].t - tree.origin) for tree, s, j in todo]
        lo = min(delays, default=0.0)
        for (tree, s, j), d in zip(todo, delays):
            self.push(tree, s, j, t0 + d - lo)
        self.handoff_streams = len(todo)
        for tree in {t.tid: t for t, _, _ in todo}.values():
            self.tree_idle_cap(tree, t0)
