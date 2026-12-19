"""Placement census of the prefill pools (plan 102 stage 0): opt-in `FLASHNEXT_PLACE_CENSUS=1`, default off.

The question it answers: when a pool's step runs one chip (DP group) full and leaves the others partly idle, is there
work bound to the full chip that another chip could have run, if any group could restore any prefix (a pooled host
tier) and placement followed load? Today a request waits for the group whose trie holds its prefix
(AgentXScheduler._place / admit), so that work exists only as a backlog of one group.

Additive and read-only: nothing here enters a decision. After each carrying step (one step-trace row) the leader
(rank 0) reads the scheduler's state, as that step's admission and composition left it, and adds to the row:

- `pc`: one list per DP group, fields PC_FIELDS:
  - wait_n / wait_rows / wait_dev / wait_host: the requests of the waiting list targeted at the group (not admitted:
    the group refused them, or an earlier request queued there was refused), the rows each would compute there (its
    prompt less the deeper of its device and host prefixes there, host_gain_ok as admission takes it) and the summed
    depths of those device / host prefixes (memoized by this step's admission: no trie walk);
  - pend_n / pend_rows: admitted requests of the group in prefill that have computed nothing yet (queued behind the
    group's earlier requests, or a host restore still landing), with the rows left (prompt less restored depth);
  - held_n: requests whose prompt is done and that hold their seat for their export; run_n: every running request of
    the group (held and prefilling) against max_num_seqs.
- `pc_free`: [n, rows] of the waiting requests with no target (no cached prefix, no sticky group).
- `pc_mov`: rows of work bound to a group (wait + pend) while another group of the pool ran under T rows this step.
- `pc_use`: the part of it the other groups could have run in this step: per group min(its bound rows, the idle rows
  of the other groups that had a free seat), capped at the pool's idle rows with a free seat.

The rows each group ran are already the row's `chips[g][1]`; plan 97's `sched_waiting` (the waiting list after the
step), when the row carries it, equals sum(wait_n) + pc_free[0]. stats()["pd"]["census"] sums the same over the
carrying steps (the state samples carry it), with the census's own wall time.
"""

from __future__ import annotations

import os
import time

CENSUS_ENV = "FLASHNEXT_PLACE_CENSUS"
PC_FIELDS = ("wait_n", "wait_rows", "wait_dev", "wait_host", "pend_n", "pend_rows", "held_n", "run_n")


def census_enabled(env=None) -> bool:
    """FLASHNEXT_PLACE_CENSUS: "1" on; unset, "" or "0" off (the default)."""
    return (os.environ if env is None else env).get(CENSUS_ENV, "0").strip().lower() in ("1", "on", "true", "yes")


class PlaceCensus:
    """One prefill pool's census (the leader's scheduler): `step(sched, row)` after each carrying step's row, `summary()`
    for stats. G DP groups of T rows per step, max_seqs seats per group."""

    def __init__(self, G: int, T: int, max_seqs: int):
        self.G, self.T, self.max_seqs = G, T, max_seqs
        # sums over carrying steps: rows run, idle rows (T - rows per group), idle rows with a free seat, bound rows
        # (wait + pend), movable and usable rows (pc_mov / pc_use), steps with a full group and their idle rows on the
        # groups under T, the free waiting rows, the requests counted, the census's own wall time
        self.tot = dict(steps=0, rows=0, idle=0, room=0, bound=0, mov=0, use=0, mov_steps=0, full_steps=0,
                        full_idle=0, wait_rows=0, pend_rows=0, free_rows=0, wait_n=0, pend_n=0, free_n=0, held_n=0,
                        seats_full=0, census_s=0.0)

    def step(self, sched, row: dict) -> None:
        t0 = time.perf_counter()
        G, T = self.G, self.T
        pc = [[0, 0, 0, 0, 0, 0, 0, 0] for _ in range(G)]
        free_n = free_rows = 0
        gain_ok = sched.host_gain_ok
        for s in sched.waiting:
            g = s.target
            if g is None:  # free: the deepest prefix its admission attempts saw on any group (0 when none)
                d = 0
                for m in s.memo.values():
                    d = max(d, m[1].depth if m[1] is not None else 0, m[3].depth if m[3] is not None else 0)
                free_n += 1
                free_rows += len(s.prompt) - d
                continue
            m = s.memo.get(g)
            dev = m[1].depth if m is not None and m[1] is not None else 0
            host = m[3].depth if m is not None and m[3] is not None else 0
            c = pc[g]
            c[0] += 1
            c[1] += len(s.prompt) - (host if host and gain_ok(host, dev) else dev)
            c[2] += dev
            c[3] += host
        for g in range(G):
            c = pc[g]
            run = sched.running[g]
            c[7] = len(run)
            for s in run:
                if not s.in_prefill:
                    c[6] += 1
                elif s.done_prompt == s.depth:  # admitted, nothing computed yet
                    c[4] += 1
                    c[5] += len(s.prompt) - s.depth
        rows = [ch[1] for ch in row["chips"]]
        idle = [max(0, T - r) for r in rows]
        room = [idle[g] if pc[g][7] < self.max_seqs else 0 for g in range(G)]
        bound = [c[1] + c[5] for c in pc]
        s_idle, s_room = sum(idle), sum(room)
        mov = use = 0
        for g in range(G):
            if bound[g] and s_idle - idle[g] > 0:
                mov += bound[g]
                use += min(bound[g], s_room - room[g])
        use = min(use, s_room)
        row.update(pc=pc, pc_free=[free_n, free_rows], pc_mov=mov, pc_use=use)
        t = self.tot
        t["steps"] += 1
        t["rows"] += sum(rows)
        t["idle"] += s_idle
        t["room"] += s_room
        t["bound"] += sum(bound)
        t["mov"] += mov
        t["use"] += use
        t["mov_steps"] += mov > 0
        if max(rows) >= T:
            t["full_steps"] += 1
            t["full_idle"] += sum(i for r, i in zip(rows, idle) if r < T)
        t["wait_rows"] += sum(c[1] for c in pc)
        t["pend_rows"] += sum(c[5] for c in pc)
        t["free_rows"] += free_rows
        t["wait_n"] += sum(c[0] for c in pc)
        t["pend_n"] += sum(c[4] for c in pc)
        t["free_n"] += free_n
        t["held_n"] += sum(c[6] for c in pc)
        t["seats_full"] += sum(c[7] >= self.max_seqs for c in pc)
        t["census_s"] += time.perf_counter() - t0

    def summary(self) -> dict:
        return dict(self.tot, census_s=round(self.tot["census_s"], 6), G=self.G, T=self.T, max_seqs=self.max_seqs,
                    fields=list(PC_FIELDS))
