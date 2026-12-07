"""Replicated SPMD scheduler: seed serve.py's admission, step composition, forwards and release, fed by live records.

Every rank of a replica runs one `Scheduler` over its own `Engine`. The leader (rank 0) broadcasts the same ordered
record list to all ranks before each step, and every rank applies it at the same point, so the sequences of
`new_request` / `release` / `decode_step` / `prefill_step` calls are identical on all ranks by construction.
Only the input side differs from seed serve.py: requests come from the broadcast records (`new`, `cancel`) instead
of a clock-driven synthetic workload, and generation stops at the request's EOS ids unless `ignore_eos`.
The code below keeps the seed's names and order (see `flashnext/neuron/engine/serve.py`, main_rank loop):
  - admission: FIFO; the head request goes to the eligible DP group with the fewest running requests (ties: lowest
    index); eligible = fewer than max_num_seqs running, enough unreserved KV blocks for prompt + max_new + k+1
    (whole-request reservation, no preemption), and at least k+1 free state slots;
  - composition: per group every running request past its prompt decodes; the oldest request still in prefill gets
    one chunk of min(remaining, max_batch_tokens - decode rows, largest prefill bucket), skipped below min_chunk;
  - forwards: `decode_step` then `prefill_step(items, follow)`, each only when it has work;
  - release: finished requests are removed, unreserved and released at step end, decode emissions first.
The engine is used only through the public API seed serve.py uses; this module imports neither torch nor it.
"""

from __future__ import annotations

import time


class Seq:
    __slots__ = ("rid", "request_id", "prompt", "max_new", "ignore_eos", "eos", "req", "group", "done_prompt",
                 "n_out", "reserved")

    def __init__(self, rec: dict):
        self.rid = rec["rid"]
        self.request_id = rec["request_id"]
        self.prompt = rec["prompt"]
        self.max_new = rec["max_new"]
        self.ignore_eos = rec["ignore_eos"]
        self.eos = frozenset(rec["eos"])
        self.req = None
        self.group = None
        self.done_prompt = 0
        self.n_out = 0
        self.reserved = 0

    @property
    def in_prefill(self):
        return self.done_prompt < len(self.prompt)


class StepInfo:
    """What one engine step did (for the opt-in timeline)."""
    __slots__ = ("n_dec", "n_pre", "emitted", "t_exec", "t_end", "launches", "forwards", "admitted", "cancelled",
                 "finished")


class Scheduler:
    def __init__(self, eng, ecfg, *, max_num_seqs: int, max_batch_tokens: int, min_chunk: int, block: int,
                 emit=None, trace: bool = False, clock=time.time):
        """eng: the rank's Engine (or a stand-in with the same API). ecfg: its EngineConfig.
        emit(kind, items, t): leader-only callback to the frontend, called as soon as each forward returns;
        kinds: "admit" [(rid, group)], "cancelled" [rid], "tokens" [(rid, tokens, finish_reason | None)]."""
        self.eng, self.ecfg = eng, ecfg
        self.G = eng.n_groups
        self.k = ecfg.mtp_k
        self.L = self.k + 1
        self.max_seqs = min(max_num_seqs, max(ecfg.decode_buckets))
        self.budget = max_batch_tokens
        self.min_chunk = min_chunk
        self.block = block
        self.cap_blocks = ecfg.num_blocks - 1
        self.max_chunk = max(ecfg.prefill_buckets)
        self.waiting: list[Seq] = []
        self.running: list[list[Seq]] = [[] for _ in range(self.G)]
        self.reserved = [0] * self.G
        self.live: dict[int, Seq] = {}  # rid -> waiting or running Seq
        self.last_rid = -1  # engine rids are per-replica, strictly increasing and never reused
        self.emit = emit
        self.trace = trace
        self.clock = clock

    def idle(self) -> bool:
        return not self.waiting and not any(self.running)

    # ------------------------------------------------------------------------------------------ records
    def apply(self, records) -> list[int]:
        """Apply broadcast records in FIFO order at the step boundary; returns the rids cancelled here."""
        cancelled = []
        for rec in records:
            rid = rec["rid"]
            if rec["op"] == "new":
                if rid <= self.last_rid:
                    raise ValueError(f"engine request id {rid} is not increasing (last {self.last_rid})")
                self.last_rid = rid
                s = Seq(rec)
                self.live[rid] = s
                self.waiting.append(s)
                continue
            s = self.live.pop(rid, None)  # cancel: unknown or finished rids are no-ops
            if s is None:
                continue
            if s.group is None:
                self.waiting.remove(s)
            else:
                self.running[s.group].remove(s)
                self.reserved[s.group] -= s.reserved
                self.eng.release(s.req)
            cancelled.append(rid)
        return cancelled

    # ------------------------------------------------------------------------------------------ seed logic
    def admit(self, now) -> list:
        """Seed admission (FIFO, least-loaded group with capacity, whole-request block reservation)."""
        eng, ecfg, G, L = self.eng, self.ecfg, self.G, self.L
        running, reserved, waiting = self.running, self.reserved, self.waiting
        admitted = []
        while waiting:
            s = waiting[0]
            need = -(-(len(s.prompt) + s.max_new + L) // self.block)
            cands = [g for g in range(G) if len(running[g]) < self.max_seqs and reserved[g] + need <= self.cap_blocks
                     and len(eng.alloc(g).free_slots) >= ecfg.slots_per_request]
            if not cands:
                break
            g = min(cands, key=lambda x: (len(running[x]), x))
            waiting.pop(0)
            s.group, s.reserved = g, need
            reserved[g] += need
            s.req = eng.new_request(group=g, rid=s.rid)
            running[g].append(s)
            admitted.append((s.rid, g))
        return admitted

    def compose(self):
        """Seed step composition: decode lists, one prefill chunk per group (+ follow token), prefill owners."""
        running, L = self.running, self.L
        dec = [[s for s in running[g] if not s.in_prefill] for g in range(self.G)]
        items, follow, pre_seq = [], [], []
        for g in range(self.G):
            left = self.budget - len(dec[g]) * L
            p = next((s for s in running[g] if s.in_prefill), None)
            c = 0
            if p is not None:
                c = min(len(p.prompt) - p.done_prompt, left, self.max_chunk)
            if p is None or c < min(self.min_chunk, len(p.prompt) - p.done_prompt):
                items.append(None), follow.append(None), pre_seq.append(None)
                continue
            part = p.prompt[p.done_prompt : p.done_prompt + c]
            end = p.done_prompt + c
            items.append((p.req, part))
            follow.append(p.prompt[end] if end < len(p.prompt) else None)
            pre_seq.append(p)
        return dec, items, follow, pre_seq

    @staticmethod
    def clip(s: Seq, toks):
        """Emitted tokens of one forward for `s`: clipped to the remaining max_new, then (unless ignore_eos) cut
        after the first stop id. Returns (tokens, finish_reason | None)."""
        toks = list(toks[: s.max_new - s.n_out])
        reason = None
        if not s.ignore_eos:
            for i, t in enumerate(toks):
                if t in s.eos:
                    toks = toks[: i + 1]
                    reason = "eos"
                    break
        s.n_out += len(toks)
        if reason is None and s.n_out >= s.max_new:
            reason = "length"
        return toks, reason

    # ------------------------------------------------------------------------------------------ one step
    def step(self, records) -> StepInfo | None:
        """Apply records, admit, and run one engine step. None when nothing was runnable (idle)."""
        eng, G, emit = self.eng, self.G, self.emit
        now = self.clock()
        cancelled = self.apply(records)
        admitted = self.admit(now)
        if emit is not None:
            if cancelled:
                emit("cancelled", cancelled, now)
            if admitted:
                emit("admit", admitted, now)
        dec, items, follow, pre_seq = self.compose()
        has_dec = any(dec)
        has_pre = any(it is not None for it in items)
        if not has_dec and not has_pre:
            return None
        info = StepInfo()
        info.t_exec = time.perf_counter()
        launches0 = eng.launches if self.trace else 0
        eng.forwards = []
        finished: list[Seq] = []
        emitted = 0
        if has_dec:
            res = eng.decode_step([[s.req for s in d] for d in dec])
            t = self.clock()
            out = []
            for g in range(G):
                for s, toks in zip(dec[g], res[g]):
                    toks, reason = self.clip(s, toks)
                    out.append((s.rid, toks, reason))
                    emitted += len(toks)
                    if reason is not None:
                        finished.append(s)
            if emit is not None:
                emit("tokens", out, t)
        if has_pre:
            nxt, _ = eng.prefill_step(items, follow)
            t = self.clock()
            out = []
            for g, s in enumerate(pre_seq):
                if s is None:
                    continue
                s.done_prompt += len(items[g][1])
                if not s.in_prefill:
                    toks, reason = self.clip(s, [nxt[g]])
                    out.append((s.rid, toks, reason))
                    emitted += len(toks)
                    if reason is not None:
                        finished.append(s)
            if out and emit is not None:
                emit("tokens", out, t)
        info.t_end = time.perf_counter()
        for s in finished:
            self.running[s.group].remove(s)
            self.reserved[s.group] -= s.reserved
            eng.release(s.req)
            del self.live[s.rid]
        info.n_dec = [len(d) for d in dec]
        info.n_pre = [len(it[1]) if it is not None else 0 for it in items]
        info.emitted = emitted
        info.admitted = len(admitted)
        info.cancelled = len(cancelled)
        info.finished = len(finished)
        if self.trace:
            info.launches = eng.launches - launches0
            info.forwards = eng.forwards
        else:
            info.launches, info.forwards = 0, None
        return info
