"""The agentx-harness (agentx-harness 1.0.13, aiperf scenario `agentx`) replayed from a pinned corpus on a simulator's
virtual clock: lanes, primers, the accelerated warm-up, the handoff, the window, recycling, fan-out and the idle caps.
Model-agnostic: a model stack's simulator supplies the runner (its schedulers on virtual clocks) and the accounting
(`result`); `agentx_corpus` rebuilds the trace trees. First written for GLM-5.3-Flash (glm-agentx-uc-c32 calibration
002, `merlin/serving/glm5_flash/sim/agentx_harness.py`); Qwen3.8-Flash-Next's simulator uses it too.

The runner protocol (duck-typed): `replicas` (each with `clock.now_s`, `sched.idle()`, `load` and `replica_id`),
`submit(rid, ids, out, *, arrive_s, safe, salt, replica, **submit_kwargs)` and `step_replica(replica)` -> the rids
finished by that step.

Harness mechanics modeled:
  lanes      `concurrency` lanes; lane i snapshots trace i of the first `entries` at its seeded t*; a lane whose tree
             (root and every child stream) has drained recycles into the next trace of the sequential sampler, which
             wraps over the `entries` traces, from turn 0 with a new cache-bust marker (no cache shared across trees).
  primers    every stream live at t* re-sends its last turn before t* (max_tokens 1, its whole context cold),
             spread so every lane's t* lands at once (leads capped at the 10 s system idle cap).
  warm-up    when every primer is back: each lane replays its tree with zero delays and max_tokens 1, until each lane
             has sent `warmup_per_lane` requests (10 by default) (later turns are held for the handoff); then everything drains.
  handoff    every held stream resumes at its turn's recorded offset from the tree's replay origin (t* for a snapshot
             tree, turn 0 for a recycled one), less the phase-wide minimum, capped by the 300 s trace idle cap: j37's
             first window requests match this to 0.1 s (19 of 26 main / flat streams start at exactly 300 s).
  window     per-stream end-to-start delays; a branch recorded as starting while its spawning turn ran is sent with that
             turn, each child at its recorded offset from the turn's start (j17 / j37 / j40 / j42 / j34 / j21: 34 of 39
             such children within 1 s), any other after the turn completes, at its offset from the branch start; joins;
             the cross-stream frontier within each replay scope; a tree idle longer than 300 s jumps ahead (trace idle
             cap), and so does the whole system after 10 s with nothing in flight (system idle cap). Nothing is sent
             after the window; the grace lets requests in flight finish.
  accounting tok/s/chip = (prompt + output tokens of the window's requests finished by window + grace) / (window + grace,
             or the last response if earlier) / chips: aiperf's total_token_throughput over the profiling phase.
  routing    the frontend's content-addressed RouteTable over the prompt's 256-token blocks (`route`).
Not modeled: request failures and retries, the harness's own dispatch latency, the chat template's ~23 extra prompt
tokens per request (they shift the 256-token block boundaries the route table hashes; the sharing is the same).
"""

from __future__ import annotations

import heapq
from collections import OrderedDict
from typing import Any

from . import agentx_corpus as AC

WARMUP_PER_LANE = 10  # the agentx scenario's default warmup_requests_per_lane
TOKEN_BASE = 1000
PAD_BASE = 1 << 30
PRIMER, ACCEL, PROFILE = 0, 1, 2
ROUTE_BLOCK, ROUTE_CAP = 256, 1 << 20  # a content-addressed frontend route table's block and capacity
THINK_CAP_S = 300.0  # the harness's idle cap per tree
SYSTEM_IDLE_CAP_S = 10.0  # the harness's --system-idle-gap-cap-seconds (auto-set by the agentx scenario)
WINDOW_S = 900.0
GRACE_S = 30.0
CHECKPOINT_S = 300.0  # the running tok/s/chip marks


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (numpy's default), 0.0 for an empty list."""
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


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



class AgentXHarness:
    """One agentx-harness run (warm-up + window) on the given corpus rows, driving `runner`. Subclasses implement
    `result()` (the accounting) and may override `mark()` (the counters snapshotted when the window opens)."""

    def __init__(self, runner: Any, rows: list[dict], *, lanes: int, seed: int = AC.SEED, window_s: float = WINDOW_S,
                 grace_s: float = GRACE_S, warmup_per_lane: int = WARMUP_PER_LANE):
        self.runner = runner
        self.plans = [AC.build_plan(r) for r in rows]
        self.lanes, self.seed, self.window_s, self.grace_s = lanes, seed, window_s, grace_s
        self.quota = warmup_per_lane
        self.heap: list[tuple[float, int, int, int, int]] = []  # (due, seq, tree, stream, turn)
        self.seq = 0
        self.trees: dict[int, _Tree] = {}
        self.lane_tree: list[_Tree | None] = [None] * lanes
        self.next_trace = 0
        self.phase = PRIMER
        self.sent_by_lane = [0] * lanes
        self.budget_reached = False
        self.held: list[tuple[_Tree, int, int]] = []
        self.meta: dict[int, dict[str, Any]] = {}
        self.rid = 0
        self.t0: float | None = None
        self.routes: OrderedDict = OrderedDict()
        self.handoff_streams = 0
        self.pad = PAD_BASE
        self.at_w: dict[str, Any] = {}

    # ------------------------------------------------------------------------------------------------ bookkeeping
    def now(self) -> float:
        return max(r.clock.now_s for r in self.runner.replicas)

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
        return ids or [self.pad]

    def submit(self, tree: _Tree, sid: int, k: int, now: float, *, primer: bool = False) -> None:
        tr = tree.plan.streams[sid].turns[k]
        self.rid += 1
        warm = primer or self.phase != PROFILE
        out = 1 if warm else tr.osl
        ids = self.prompt(tree, tr)
        self.runner.submit(self.rid, ids, out, arrive_s=now, safe=max(0, len(ids) - 64), salt=tree.tid,
                           replica=self.route(tree, tr, len(ids)), **self.submit_kwargs(tree, sid))
        self.meta[self.rid] = {"tree": tree.tid, "sid": sid, "k": k, "len": len(ids), "warm": warm, "primer": primer,
                               "kind": tree.plan.streams[sid].kind, "sent": now}
        if not primer:
            tree.inflight += 1
            if sid == 0:
                self.spawn(tree, k, now, overlap=True)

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

    def submit_kwargs(self, tree: _Tree, sid: int) -> dict[str, Any]:
        """Extra keyword arguments of the runner's submit (e.g. a session's correlation id); none by default."""
        return {}

    def route(self, tree: _Tree, tr: AC.Turn, n: int) -> int | None:
        """The frontend's RouteTable: the prompt's chained 256-token block keys (salted per tree) go to the replica of
        the deepest known block, else to the least-loaded replica; every key is then recorded (LRU). Subagents start
        with their own system prompt (112 of the first 48 traces' 123 subagents differ from the root in the first 256
        tokens), so they route apart from their root: j37's engine logs put 117ebe75's subagents on one replica and its
        root on the other."""
        per = ROUTE_BLOCK // AC.BLOCK
        keys, prev = [], ("salt", tree.tid)
        for i in range(min(n // ROUTE_BLOCK, len(tr.hashes) // per)):
            prev = hash((prev, tr.hashes[i * per:(i + 1) * per]))
            keys.append(prev)
        found = None
        for k in keys:
            r = self.routes.get(k)
            if r is None:
                break
            found = r
        if found is None:
            found = min(self.runner.replicas, key=lambda r: (r.load, r.replica_id)).replica_id
        for k in keys:
            self.routes[k] = found
            self.routes.move_to_end(k)
        while len(self.routes) > ROUTE_CAP:
            self.routes.popitem(last=False)
        return found

    # --------------------------------------------------------------------------------------------------- dispatch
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

    # --------------------------------------------------------------------------------------------------- phases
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

    def run(self, max_steps: int = 5_000_000) -> dict[str, Any]:
        runner = self.runner
        seeds = [st for lane in range(self.lanes) for st in self.snapshot(lane)]
        max_lead = max((st[3] for st in seeds if st[3] is not None), default=0.0)
        primers: list[tuple[float, _Tree, int, int]] = []
        for tree, s, j, lead in seeds:
            if lead is not None:
                primers.append((max_lead - lead, tree, s, j - 1))
        primers.sort(key=lambda p: p[0])
        primers_left = len(primers)
        t_accel = None
        steps = 0
        if not primers:
            t_accel = 0.0
        while steps < max_steps:
            active = [r for r in runner.replicas if not r.sched.idle()]
            t_step = min((r.clock.now_s for r in active), default=float("inf"))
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
            if self.phase == PROFILE and self.heap and not active:
                skip = self.heap[0][0] - self.now() - SYSTEM_IDLE_CAP_S
                if skip > 0:
                    self.shift(skip)
            t_arr = self.heap[0][0] if self.heap else float("inf")
            if self.phase == ACCEL and not active and (self.budget_reached or not self.heap):
                self.start_window(self.now())
                continue
            if self.t0 is not None and min(t_step, t_arr) > self.t0 + self.window_s + self.grace_s:
                break
            if t_step == float("inf") and t_arr == float("inf"):
                break
            if self.heap and t_arr <= t_step + 1e-12:
                due, _, tid, s, j = heapq.heappop(self.heap)
                self.dispatch(self.trees[tid], s, j, due)
                continue
            rep = min(active, key=lambda r: (r.clock.now_s, r.replica_id))
            for r_id in runner.step_replica(rep):
                m = self.meta[r_id]
                now = rep.clock.now_s
                if m["primer"]:
                    primers_left -= 1
                    if primers_left == 0:
                        t_accel = self.now()
                    continue
                self.complete(self.trees[m["tree"]], m["sid"], m["k"], now)
            steps += 1
        return self.result()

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
        self.at_w = self.mark()

    def mark(self) -> dict[str, Any]:
        """The runner's counters when the window opens (the accounting subtracts them)."""
        return {}

    def result(self) -> dict[str, Any]:
        raise NotImplementedError
