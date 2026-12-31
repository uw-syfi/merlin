"""The agentx-harness's warm-up and window, replayed from the pinned corpus through the real schedulers on the virtual
clock (glm-agentx-uc-c32 calibration 002); and the measured request stream of one run (its profile_export.jsonl) as a
fixed-arrival trace, to check the cost model on the stream the hardware actually served.

Harness mechanics modeled (agentx-harness 1.0.13; `agentx_corpus` rebuilds the trees):
  lanes      `concurrency` lanes; lane i snapshots trace i of the first `entries` at its seeded t*; a lane whose tree
             (root and every child stream) has drained recycles into the next trace of the sequential sampler, which
             wraps over the `entries` traces, from turn 0 with a new cache-bust marker (no cache shared across trees).
  primers    every stream live at t* re-sends its last turn before t* (max_tokens 1, its whole context cold),
             spread so every lane's t* lands at once (leads capped at the 10 s system idle cap).
  warm-up    when every primer is back: each lane replays its tree with zero delays and max_tokens 1, until each lane
             has sent `warmup_per_lane` (10) requests (later turns are held for the handoff); then everything drains.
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

Options (glm-agentx-uc-c32 plan 13): deployment "colocated" (the profile's replicas, `Glm5SimRunner`) or "pd" (one
prefill pool and one decode pool, `pd_runner.PDSimRunner` with a `PDConfig`); salt "tree" (the prefix cache's salt is the
tree: every stream of a tree shares its prefixes) or "conv" (one salt per conversation stream, (tree, stream): the
corpus' streams share no KV, the salting that reproduces j16, calibration 003c and runs/c32-miss-j31); keep_host: the
replayed run's host-tier hit rule (`sim_runner.pin_host_hit`), plan 8's keep-on-hit (integration B onwards) or, without
it, the consume rule of every run before plan 8. `progress_s`: the window's cumulative tok/s/chip at these times too (a
measured run's progress lines report its harness's running totals at their block times, e.g. j16's rt).
Calibration 006 (j74 / j75): `primer_order` (the service's arrival order of the primers sent at once: "lane", "length"
= shortest prompt first as the client delivers them, or a measured run's order, `primer_order_of`) and `phase_duration`
(aiperf's 930 s denominator when the grace period times out). The per-request records carry the first-token time, the
output count, the replica and whether the request finished; `totals.per_replica` splits the busy time as a run's
final_state replicas[] does. Calibration 007 (j95 / j96): `frontend` (ms, us per prompt token), the frontend's
pre-submit time (the client's request_ack - request_start): a request reaches the service, and is routed, that long
after its send (TTFT and latency still count from the send); a P/D replay's records carry each request's stage times.
"""

from __future__ import annotations

import heapq
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

from merlin.serving.glm5_flash.service import settings as S
from merlin.sim.schema import StepCostModel

from . import agentx_corpus as AC
from .agentx_uc import CHECKPOINT_S, GRACE_S, SYSTEM_IDLE_CAP_S, THINK_CAP_S, WINDOW_S
from .sim_runner import Glm5SimRunner, _percentile

WARMUP_PER_LANE = 10  # the agentx scenario's warmup_requests_per_lane
# the tasks' --conversation-num-dataset-entries by concurrency (glm-agentx-uc-c1 / -c32: 900 s; -c64: one hour)
ENTRIES = {1: 8, 32: 48, 64: 393}
TOKEN_BASE = 1000
PAD_BASE = 1 << 30
PRIMER, ACCEL, PROFILE = 0, 1, 2
ROUTE_BLOCK, ROUTE_CAP = 256, 1 << 20  # service.frontend.RouteTable.BLOCK / CAP (not imported: the frontend needs aiohttp)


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
    """One agentx-harness run (warm-up + window) on the corpus' first `entries` traces."""

    def __init__(self, prof: S.Profile, cost_model: StepCostModel, rows: list[dict], *, lanes: int, seed: int = AC.SEED,
                 window_s: float = WINDOW_S, grace_s: float = GRACE_S, warmup_per_lane: int = WARMUP_PER_LANE,
                 mtp_k: int | None = None, mtp_al: float | None = None, xmove: bool = False,
                 snap_align: int | None = None, salt: str = "tree", keep_host: bool = False,
                 deployment: str = "colocated", pd: Any = None, progress_s: tuple = (), phase_duration: bool = False,
                 primer_order: Any = None, frontend: tuple = (0.0, 0.0)):
        kw = dict(cost_model=cost_model, mtp_k=mtp_k, mtp_al=mtp_al, xmove=xmove, snap_align=snap_align,
                  keep_host=keep_host)
        self.phase_duration = phase_duration
        self.primer_order = primer_order  # `_primer_key`: None / "lane" | "length" | trace ids in send order
        # calibration 007: the frontend's pre-submit time (ms, us per prompt token): the request reaches the service's
        # scheduler that long after its send (the HTTP body read, the chat template and tokenizer, the route table:
        # the client's request_ack - request_start, j74 / j75 / j95 / j96: 4-30 ms + 2.30-2.77 us per prompt token);
        # TTFT and latency still count from the send. (0, 0): calibrations <= 006
        self.fe_ms, self.fe_us = (float(frontend[0]), float(frontend[1]))
        self.deliver: list[tuple[float, int, tuple]] = []  # (due, rid, (tree, turn, ids, max_tokens, salt))
        self._primer_rank: dict[str, int] = {}
        if primer_order not in (None, "lane", "length"):
            for tid in primer_order:
                self._primer_rank.setdefault(str(tid)[:8], len(self._primer_rank))
        if deployment == "pd":
            from .pd_runner import PDSimRunner

            self.runner = PDSimRunner(prof, pd=pd, **kw)
            self.runner.arrival_hint = self.next_send_s
        elif deployment == "colocated":
            self.runner = Glm5SimRunner(prof, **kw)
        else:
            raise ValueError(f"deployment {deployment!r}: 'colocated' | 'pd'")
        if salt not in ("tree", "conv"):
            raise ValueError(f"salt {salt!r}: 'tree' | 'conv'")
        self.salt, self.deployment, self.progress_s = salt, deployment, tuple(progress_s)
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

    # ------------------------------------------------------------------------------------------------ bookkeeping
    def now(self) -> float:
        return max(r.clock.now_s for r in self.runner.replicas)

    def next_send_s(self) -> float | None:
        """The next scheduled send or frontend delivery (None: none scheduled)."""
        t = [x[0][0] for x in (self.heap, self.deliver) if x]
        return min(t) if t else None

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
        salt = ("conv", tree.tid, sid) if self.salt == "conv" else tree.tid
        fe = (self.fe_ms + self.fe_us * len(ids) * 1e-3) * 1e-3
        rep = None
        if fe > 0.0:  # (calibration 007: delivered, and routed, after the frontend's pre-submit time)
            heapq.heappush(self.deliver, (now + fe, self.rid, (tree, tr, ids, out, salt)))
        else:
            rep = self.route(tree, tr, len(ids))
            self.runner.submit(self.rid, ids, out, arrive_s=now, safe=max(0, len(ids) - 64), salt=salt, replica=rep)
        self.meta[self.rid] = {"tree": tree.tid, "sid": sid, "k": k, "len": len(ids), "warm": warm, "primer": primer,
                               "kind": tree.plan.streams[sid].kind, "sent": now, "rep": rep}
        if not primer:
            tree.inflight += 1
            if sid == 0:
                self.spawn(tree, k, now, overlap=True)

    def _deliver(self) -> None:
        """Calibration 007: the frontend's next request reaches the service (`frontend`): routed now, as the frontend
        routes after its tokenizer (the replicas' loads then count every request delivered before it)."""
        due, rid, (tree, tr, ids, out, salt) = heapq.heappop(self.deliver)
        rep = self.route(tree, tr, len(ids))
        self.meta[rid]["rep"] = rep
        self.runner.submit(rid, ids, out, arrive_s=due, safe=max(0, len(ids) - 64), salt=salt, replica=rep)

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

    def route(self, tree: _Tree, tr: AC.Turn, n: int) -> int:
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
            found = min(self.runner.route_targets(), key=lambda r: (r.load, r.replica_id)).replica_id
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
        primers.sort(key=self._primer_key)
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
            if self.phase == PROFILE and self.heap and not active and not self.deliver:
                skip = self.heap[0][0] - self.now() - SYSTEM_IDLE_CAP_S
                if skip > 0:
                    self.shift(skip)
            t_arr = self.heap[0][0] if self.heap else float("inf")
            t_del = self.deliver[0][0] if self.deliver else float("inf")  # (calibration 007: the frontend's)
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
            rep = min(active, key=lambda r: (r.clock.now_s, r.replica_id))
            for r_id in runner.step_replica(rep):
                m = self.meta[r_id]
                now = rep.clock.now_s
                if m["primer"]:
                    primers_left -= 1
                    if primers_left == 0:
                        t_accel = self.t_primed = self.now()
                    continue
                self.complete(self.trees[m["tree"]], m["sid"], m["k"], now)
            steps += 1
        return self.result()

    def _primer_key(self, p) -> tuple:
        """The service's arrival order of the primers (`primer_order`): by send time; among primers sent at once (30 of
        j74's / j75's 34 at t = 0: their leads reach the 10 s cap), "lane" (calibrations <= 005: lane order), "length"
        (calibration 006: shortest prompt first, as the client's per-request encoding delays them: j74 / j75 sent their
        30 within 0.25 s in nearly increasing length, the 433k-688k primers last) or a measured run's order (trace ids
        in send order, `primer_order_of`). The order decides each new session's replica (least active) and DP group."""
        t, tree, s, j = p
        mode = self.primer_order
        if mode in (None, "lane"):
            return (t,)
        if mode == "length":
            return (t, tree.plan.streams[s].turns[j].isl)
        rank = self._primer_rank.get(tree.plan.trace_id[:8], len(self._primer_rank))
        return (t, rank, tree.plan.streams[s].turns[j].isl)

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
        self.at_w = {"breakdown_s": dict(self.runner.breakdown_s), "prefill_steps": self.runner.prefill_steps,
                     "verify_steps": self.runner.verify_steps + self.runner.decode_steps,
                     "by_groups": list(self.runner.packing_stats()["prefill_steps_by_groups"]),
                     "by_row": dict(getattr(self.runner, "busy_by_row", {})),
                     "pool_s": (getattr(self.runner, "d_busy_s", 0.0), getattr(self.runner, "p_busy_s", 0.0))}

    # --------------------------------------------------------------------------------------------------- results
    def _pool_window(self, res: dict[str, Any]) -> dict[str, Any]:
        """P/D: each pool's stepped seconds from the window's start to the run's end (window + grace; a step is counted
        at its launch, as the runner charges it: inflation, scales and what-if deltas included) and their share of
        window + grace (the prefill pool's per prefill replica), with the prefill steps' mean busy DP groups."""
        run, (d0, p0) = self.runner, getattr(self, "at_w", {}).get("pool_s", (0.0, 0.0))
        span = self.window_s + self.grace_s
        d_s, p_s = run.d_busy_s - d0, run.p_busy_s - p0
        by = res.get("prefill_steps_by_groups") or []
        n = sum(by)
        return dict(span_s=span, d_busy_s=d_s, p_busy_s=p_s, d_busy_share=d_s / span,
                    p_step_share=p_s / span / max(1, run.n_prefill),
                    p_groups_per_step=sum((i + 1) * c for i, c in enumerate(by)) / n if n else 0.0)

    def result(self) -> dict[str, Any]:
        res = window_result(self.runner, self.meta, self.t0, self.window_s, self.grace_s, getattr(self, "at_w", {}),
                            progress_s=self.progress_s, phase_duration=self.phase_duration)
        res.update(deployment=self.deployment, salt=self.salt,
                   keep_host=any(getattr(r.sched.cache, "keep_on_hit", False) for r in self.runner.replicas
                                 if r.sched.cache is not None))
        if hasattr(self.runner, "pd_stats"):
            res["pd"] = self.runner.pd_stats()
            res["pd"]["window"] = self._pool_window(res)
        reqs = []
        in_flight = self.runner.in_flight()
        for r_id, m in self.meta.items():
            tree, rec = self.trees[m["tree"]], self.runner.request_record(r_id)
            tr = tree.plan.streams[m["sid"]].turns[m["k"]]
            reqs.append({"trace": tree.plan.trace_id, "lane": tree.lane, "kind": m["kind"], "src": list(tr.src),
                         "isl": m["len"], "osl": tr.osl, "sent": m["sent"] - self.t0, "cached": rec["cached_tokens"],
                         "first": None if rec["first_token_s"] is None else rec["first_token_s"] - self.t0,
                         "done": None if rec["last_token_s"] is None else rec["last_token_s"] - self.t0,
                         "out": rec["output_tokens"], "fin": r_id not in in_flight, "rep": m.get("rep"),
                         "phase": "primer" if m["primer"] else "warmup" if m["warm"] else "profiling",
                         **({"stages": {k: v - self.t0 for k, v in rec["stages"].items()}} if rec.get("stages")
                            else {})})
        res.update(window_requests=reqs)
        res.update(primers_done_s=getattr(self, "t_primed", None))  # (the warm-up's primer phase: j74 1,527 s, j75 800 s)
        res.update(seed=self.seed, lanes=self.lanes, entries=len(self.plans), handoff_streams=self.handoff_streams,
                   warmup_requests=sum(1 for m in self.meta.values() if m["warm"]),
                   trees=len(self.trees), traces_drawn=self.next_trace)
        return res


def window_result(runner: Glm5SimRunner, meta: dict[int, dict[str, Any]], t_w: float | None, window_s: float,
                  grace_s: float, at_w: dict[str, Any], progress_s: tuple = (),
                  phase_duration: bool = False) -> dict[str, Any]:
    """The harness's accounting of the window (the keys of agentx_uc.run_agentx_uc_window, plus the stream mix,
    in-flight concurrency, prefix-cache reuse and busy time per step row). progress_s: the cumulative tok/s/chip of
    the requests finished by each of these window times too (`progress`)."""
    in_flight = runner.in_flight()
    ins: list[int] = []
    outs: list[int] = []
    ttfts: list[float] = []
    tpots: list[float] = []
    done: list[tuple[float, int, float | None]] = []
    kinds: dict[str, int] = {}
    cached = 0
    spans: list[tuple[float, float]] = []
    t_last = (t_w or 0.0) + window_s
    cached_by = getattr(runner, "_cached_by_rid", {})
    cancelled = 0
    for r_id, m in meta.items():
        if t_w is None or m["warm"] or m["sent"] < t_w:
            continue
        rec = runner.request_record(r_id)
        end = rec["last_token_s"] if rec["last_token_s"] is not None and r_id not in in_flight else float("inf")
        spans.append((m["sent"], min(end, t_w + window_s + grace_s)))
        if end > t_w + window_s + grace_s:
            cancelled += 1
            continue
        ins.append(m["len"])
        outs.append(rec["output_tokens"])
        kinds[m["kind"]] = kinds.get(m["kind"], 0) + 1
        cached += cached_by.get(r_id, 0)
        ttfts.append((rec["first_token_s"] - m["sent"]) * 1e3)
        tpot = None
        if rec["output_tokens"] > 1:
            tpot = (rec["last_token_s"] - rec["first_token_s"]) * 1e3 / (rec["output_tokens"] - 1)
            tpots.append(tpot)
        done.append((rec["last_token_s"] - t_w, m["len"] + rec["output_tokens"], tpot))
        t_last = max(t_last, rec["last_token_s"])
    # phase_duration (calibration 006): aiperf's total_token_throughput divides by the profiling phase, window + grace
    # when the grace timed out (requests still in flight are cancelled: j74 / j75, 930 s), else the last response;
    # before it, always the last response (+0.3..0.7% on the 900 s replays)
    t_end = t_w + window_s + grace_s if t_w is not None else 0.0
    duration = (((t_end if cancelled and phase_duration else min(t_last, t_end)) - t_w) if t_w is not None else 0.0)
    tokens = sum(ins) + sum(outs)
    checkpoints = []
    for i in range(int(window_s // CHECKPOINT_S)):
        c = CHECKPOINT_S * (i + 1)
        by_c = [d for d in done if d[0] <= c]
        p90 = _percentile([d[2] for d in by_c if d[2] is not None], 90.0)
        checkpoints.append({"t_s": c, "requests": len(by_c), "tput_per_chip": sum(d[1] for d in by_c) / c / runner.chips,
                            "p90_intvty": 1000.0 / p90 if p90 else 0.0})
    progress = []
    for c in progress_s:
        by_c = [d for d in done if d[0] <= c]
        progress.append({"t_s": c, "requests": len(by_c), "tput_per_chip": sum(d[1] for d in by_c) / c / runner.chips})
    mean_if = peak_if = 0.0
    if t_w is not None and spans:
        ev = sorted([(a, 1) for a, b in spans] + [(b, -1) for a, b in spans])
        cur = 0
        for _, d in ev:
            cur += d
            peak_if = max(peak_if, cur)
        mean_if = sum(max(0.0, min(b, t_w + window_s) - max(a, t_w)) for a, b in spans) / window_s
    tpot50, tpot90 = _percentile(tpots, 50.0), _percentile(tpots, 90.0)
    bd = {k: v - at_w.get("breakdown_s", {}).get(k, 0.0) for k, v in runner.breakdown_s.items()}
    busy = sum(bd.values())
    rows = {k: v - at_w.get("by_row", {}).get(k, 0.0) for k, v in getattr(runner, "busy_by_row", {}).items()}
    row_busy = sum(rows.values())
    by_groups = runner.packing_stats()["prefill_steps_by_groups"]
    stats = runner.scheduler_stats()
    pre = sum(v for k, v in bd.items() if k.startswith("prefill_"))
    dec = sum(v for k, v in bd.items() if k.startswith("decode_") or k == "mtp_draft")
    return {
        "cost_model": runner.cost_model.name,
        "chips": runner.chips,
        "window_start_s": t_w,
        "duration_s": duration,
        "requests": len(ins),
        "cancelled": cancelled,
        "input_tokens": sum(ins),
        "output_tokens": sum(outs),
        "tput_per_chip": tokens / duration / runner.chips if ins and duration > 0 else 0.0,
        "isl_mean": sum(ins) / len(ins) if ins else 0.0,
        "isl_p50": _percentile(ins, 50.0),
        "isl_p90": _percentile(ins, 90.0),
        "isl_gt_262k": sum(x > 262144 for x in ins) / len(ins) if ins else 0.0,
        "isl_gt_524k": sum(x > 524288 for x in ins) / len(ins) if ins else 0.0,
        "osl_p50": _percentile(outs, 50.0),
        "osl_p90": _percentile(outs, 90.0),
        "cached_frac": cached / sum(ins) if ins else 0.0,
        "by_kind": kinds,
        "mean_in_flight": mean_if,
        "peak_in_flight": peak_if,
        "ttft_ms_p50": _percentile(ttfts, 50.0),
        "ttft_ms_p90": _percentile(ttfts, 90.0),
        "tpot_ms_p50": tpot50,
        "tpot_ms_p90": tpot90,
        "median_intvty": 1000.0 / tpot50 if tpot50 else 0.0,
        "p90_intvty": 1000.0 / tpot90 if tpot90 else 0.0,
        "checkpoints": checkpoints,
        "progress": progress,
        "prefill_steps": runner.prefill_steps - at_w.get("prefill_steps", 0),
        "verify_steps": runner.verify_steps + runner.decode_steps - at_w.get("verify_steps", 0),
        "prefill_steps_by_groups": [a - b for a, b in zip(by_groups, at_w.get("by_groups", [0] * len(by_groups)))],
        "breakdown_s": bd,
        "breakdown_pct": {k: 100.0 * v / busy for k, v in sorted(bd.items(), key=lambda kv: -kv[1]) if v > 0}
        if busy > 0 else {},
        "prefill_busy_pct": 100.0 * pre / (pre + dec) if pre + dec > 0 else 0.0,
        "busy_by_row_pct": {k: 100.0 * v / row_busy for k, v in sorted(rows.items(), key=lambda kv: -kv[1]) if v > 0}
        if row_busy > 0 else {},
        "cache_hits": stats["cache_hits"],
        "host_tier_hits": stats["host_tier_hits"],
        "spec_al": stats["spec_al"],
        "totals": run_totals(runner),
    }


def run_totals(runner: Glm5SimRunner) -> dict[str, Any]:
    """Whole-run counters, warm-up included, summed over replicas as a measured run's final /state sums them
    (steps_prefill, steps_decode and their busy seconds, prefill_steps_by_groups, prefill_rows_real / _shape,
    held_iters, the prefix cache's counters): the sim against a timed run's metrics.json, which has no window split."""
    rows = getattr(runner, "busy_by_row", {})
    cache: dict[str, float] = {}
    for r in runner.replicas:
        for k, v in (r.sched.cache.stats.items() if r.sched.cache is not None else ()):
            if isinstance(v, (int, float)):
                cache[k] = cache.get(k, 0) + v
    st = [r.sched.stats for r in runner.replicas]
    return {
        "prefill_steps": runner.prefill_steps,
        "decode_steps": runner.verify_steps + runner.decode_steps,
        "prefill_s": sum(v for k, v in rows.items() if k.startswith("prefill ")),
        "decode_s": sum(v for k, v in rows.items() if not k.startswith("prefill ")),
        "prefill_steps_by_groups": runner.packing_stats()["prefill_steps_by_groups"],
        "prefill_rows_real": sum(s.prefill_rows_real for s in st),
        "prefill_rows_shape": sum(s.prefill_rows_shape for s in st),
        "held_iters": sum(s.held_iters for s in st),
        "prefix_cache": cache,
        "per_replica": {str(k): dict(prefill_steps=v[0], prefill_s=v[1], decode_steps=v[2], decode_s=v[3],
                                     prefill_rows_real=v[4])
                        for k, v in sorted(getattr(runner, "rep_busy", {}).items())},
        "decode_ms_by_ctx": {str(c): v[1] / v[0] for c, v in sorted(getattr(runner, "dec_ctx", {}).items()) if v[0]},
        "decode_ctx_hist": {str(c): v[0] for c, v in sorted(getattr(runner, "dec_ctx", {}).items())},
    }


def run_corpus_window(prof: S.Profile, cost_model: StepCostModel, *, corpus: Path | str | None = None,
                      entries: int | None = None, lanes: int | None = None, seed: int = AC.SEED,
                      window_s: float = WINDOW_S, grace_s: float = GRACE_S, mtp_k: int | None = None,
                      mtp_al: float | None = None, xmove: bool = False, rows: list[dict] | None = None,
                      snap_align: int | None = None, salt: str = "tree", keep_host: bool = False,
                      deployment: str = "colocated", pd: Any = None, progress_s: tuple = (),
                      phase_duration: bool = False, primer_order: Any = None,
                      frontend: tuple = (0.0, 0.0)) -> dict[str, Any]:
    """The agentx-harness run on the corpus' first `entries` traces (default: the task's, by concurrency);
    deployment / pd / salt / keep_host / progress_s: `HarnessReplay` (module docstring, "Options"); phase_duration:
    `window_result`'s (calibration 006); frontend: the frontend's pre-submit time (ms, us per token; calibration
    007)."""
    lanes = lanes or prof.concurrency or 32
    entries = entries or ENTRIES.get(lanes, 48)
    rows = rows if rows is not None else AC.load_corpus(corpus, entries)
    return HarnessReplay(prof, cost_model, rows[:entries], lanes=lanes, seed=seed, window_s=window_s, grace_s=grace_s,
                         mtp_k=mtp_k, mtp_al=mtp_al, xmove=xmove, snap_align=snap_align, salt=salt,
                         keep_host=keep_host, deployment=deployment, pd=pd, progress_s=progress_s,
                         phase_duration=phase_duration, primer_order=primer_order, frontend=frontend).run()


def primer_order_of(export: Path | str, n: int = 64) -> list[str]:
    """A measured run's primer arrival order: the trace ids of its first `n` warm-up requests (profile_export.jsonl)
    in send order (`HarnessReplay(primer_order=...)`)."""
    recs = []
    for line in Path(export).read_text().splitlines():
        if line.strip():
            md = json.loads(line)["metadata"]
            if md.get("benchmark_phase") != "profiling":
                recs.append((md["request_start_ns"], md["source_trace_id"]))
    return [tid for _, tid in sorted(recs)[:n]]


def run_export_window(prof: S.Profile, cost_model: StepCostModel, export: Path | str, *,
                      corpus: Path | str | None = None, window_s: float = WINDOW_S, grace_s: float = GRACE_S,
                      mtp_k: int | None = None, mtp_al: float | None = None,
                      snap_align: int | None = None, phase_duration: bool = False) -> dict[str, Any]:
    """A run's measured request stream (profile_export.jsonl: every warm-up and window request with its measured
    prompt and output lengths and the corpus' hash ids), closed loop: a request is sent when the request of its tree
    that last finished before it was sent (measured) has finished in the sim, plus the measured gap; the window's
    first requests and those following warm-up requests are sent at their measured offsets from the window start,
    which opens when the warm-up has drained. The cost model and the schedulers on the stream the hardware served;
    adds the sim / measured TTFT and latency ratios per request."""
    recs = [json.loads(line) for line in Path(export).read_text().splitlines() if line.strip()]
    recs.sort(key=lambda x: x["metadata"]["request_start_ns"])
    need = {x["metadata"]["source_trace_id"] for x in recs}
    by_id = {row["id"]: row for row in AC.load_corpus(corpus) if row["id"] in need}
    base_ns = recs[0]["metadata"]["request_start_ns"]
    warm = [x["metadata"]["benchmark_phase"] != "profiling" for x in recs]
    t_w_meas = (min(x["metadata"]["request_start_ns"] for x, w in zip(recs, warm) if not w) - base_ns) / 1e9
    runner = Glm5SimRunner(prof, cost_model=cost_model, mtp_k=mtp_k, mtp_al=mtp_al, snap_align=snap_align)
    trees: dict[str, int] = {}
    reqs = []  # (ids, safe, osl, tree, start, end) per record, measured times relative to the first send
    pad = PAD_BASE
    for x in recs:
        md, mt = x["metadata"], x["metrics"]
        isl, osl = int(mt["input_sequence_length"]["value"]), int(mt["output_sequence_length"]["value"])
        row = by_id[md["source_trace_id"]]["requests"][md["source_outer_idx"]]
        if row.get("type") == "subagent":
            inner = row.get("requests") or [{}]
            if md.get("source_inner_idx") is not None:
                row = inner[md["source_inner_idx"]]
            else:  # older exports name the subagent entry only: its inner request with this output and length
                row = min(inner, key=lambda r: (max(1, r.get("out") or 0) != osl, abs((r.get("in") or 0) + 23 - isl)))
        ids: list[int] = []
        body = min(isl, int(row.get("in") or isl))  # the corpus prompt; the rest is the chat template's
        for h in row.get("hash_ids") or ():
            if len(ids) >= body:
                break
            ids.extend(range(TOKEN_BASE + h * AC.BLOCK, TOKEN_BASE + (h + 1) * AC.BLOCK))
        del ids[body:]
        safe = max(0, len(ids) - 64)
        if len(ids) < isl:
            ids.extend(range(pad, pad + isl - len(ids)))
            pad += isl
        tree = trees.setdefault(md.get("root_correlation_id") or md["x_correlation_id"], len(trees) + 1)
        reqs.append((ids, safe, osl, tree, (md["request_start_ns"] - base_ns) / 1e9,
                     (md["request_end_ns"] - base_ns) / 1e9, mt["time_to_first_token"]["value"] / 1e3,
                     mt["request_latency"]["value"] / 1e3, md["source_kind"].replace("weka_", "")))
    deps: dict[int | None, list[tuple[int, float]]] = {}
    anchored: list[tuple[float, int]] = []  # window requests sent at their offset from the window start
    heap: list[tuple[float, int]] = []
    for i, r in enumerate(reqs):
        prev = max((j for j in range(i) if reqs[j][3] == r[3] and reqs[j][5] <= r[4] + 1e-3),
                   key=lambda j: reqs[j][5], default=None)
        if not warm[i] and (prev is None or warm[prev]):
            anchored.append((r[4] - t_w_meas, i))
        elif prev is None:
            heap.append((r[4], i))
        else:
            deps.setdefault(prev, []).append((i, r[4] - reqs[prev][5]))
    heapq.heapify(heap)
    meta: dict[int, dict[str, Any]] = {}
    warm_left = sum(warm)
    t_w: float | None = None
    at_w: dict[str, Any] = {}
    while True:
        active = [r for r in runner.replicas if not r.sched.idle()]
        t_step = min((r.clock.now_s for r in active), default=float("inf"))
        if t_w is None and warm_left == 0:
            t_w = max(r.clock.now_s for r in runner.replicas)
            at_w = {"breakdown_s": dict(runner.breakdown_s), "prefill_steps": runner.prefill_steps,
                    "verify_steps": runner.verify_steps + runner.decode_steps,
                    "by_groups": list(runner.packing_stats()["prefill_steps_by_groups"]),
                    "by_row": dict(runner.busy_by_row)}
            for off, i in anchored:
                heapq.heappush(heap, (t_w + off, i))
        t_arr = heap[0][0] if heap else float("inf")
        if t_w is not None and min(t_step, t_arr) > t_w + window_s + grace_s:
            break
        if t_step == float("inf") and t_arr == float("inf"):
            break
        if heap and t_arr <= t_step + 1e-12:
            t, i = heapq.heappop(heap)
            if t_w is not None and t > t_w + window_s:
                continue
            ids, safe, osl, tree = reqs[i][:4]
            runner.submit(i + 1, ids, osl, arrive_s=t, safe=safe, salt=tree, session_id=tree)
            meta[i + 1] = {"tree": tree, "len": len(ids), "warm": warm[i], "sent": t, "kind": reqs[i][8]}
            continue
        rep = min(active, key=lambda r: (r.clock.now_s, r.replica_id))
        for rid in runner.step_replica(rep):
            i = rid - 1
            warm_left -= warm[i]
            for j, gap in deps.get(i, ()):
                heapq.heappush(heap, (rep.clock.now_s + gap, j))
    res = window_result(runner, meta, t_w, window_s, grace_s, at_w, phase_duration=phase_duration)
    ttft_r, lat_r = [], []
    for rid, m in meta.items():
        rec = runner.request_record(rid)
        if m["warm"] or rec["last_token_s"] is None:
            continue
        ttft_r.append((rec["first_token_s"] - m["sent"]) / max(reqs[rid - 1][6], 1e-3))
        lat_r.append((rec["last_token_s"] - m["sent"]) / max(reqs[rid - 1][7], 1e-3))
    res.update(export=str(export), sent=sum(1 for m in meta.values() if not m["warm"]), measured_warmup_s=t_w_meas,
               ttft_ratio_p50=_percentile(ttft_r, 50.0), latency_ratio_p50=_percentile(lat_r, 50.0),
               latency_ratio_p90=_percentile(lat_r, 90.0))
    return res
