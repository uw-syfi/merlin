"""The P/D decode pool's one-step-lookahead loop (plan 68): `PDDecodeLookahead`, a step_loop.run_lookahead source over
the replicated PDDecodeScheduler with the async hand-off (its records, announce, admission, import rounds, retention
and statistics are the scheduler's own; this module only moves the host's work relative to the device).

Per step on every rank, in the same order (no threads):

1. read back step N's `chain.out` and commit it (Engine.decode_complete: acceptance, slots, next tokens, drafts), then
   N's token loop (clip, outputs, spec counters, the synthetic acceptance's settle);
2. launch N + 1 (Engine.decode_launch: ids, positions, G1 / PLE window rows, PLE, sampling rows, drafts and forced
   counts from the tokens just read; its static inputs were prepared while N ran). Under plan 141's own-first
   (FLASHNEXT_DECODE_OWN_FIRST=1, Engine._own_first) step 1 commits the own group only: the other groups' ids are
   handed out with their seq_len advanced (the token loop and the dead rows below are unchanged) and their commits
   run inside this launch once its regions are queued, or at the start of `finish_step` when no launch follows.
   N + 1 was composed before N's tokens were known, so a request that N finished (length or EOS) rides it as a dead
   row: it is dropped at the launch (the batch is compacted and padded, padding rows are masked out of MoE and write
   no KV or state), so the launched batch is the synchronous loop's and no step falls back to the synchronous order;
3. while N + 1 runs: N's join barrier, imported acks with their first tokens and cancel acks (`_retire`: the rounds
   issued before N's launch have run, N was read back), N's tokens and finishes (retention, release), then N + 1's
   records, admission, y1 finishes and import round plan (`_late`), N + 1's round issue (it queues behind N + 1),
   the exchange and schedule of N + 2 and N + 2's static inputs, and the leader's statistics and SyncGc
   (pd_rank's `background`).

What the schedule of N + 2 does before N + 1's read-back is only what its composition needs: the step number, the
cancels of importing requests (they leave the import set before the join, as in PDDecodeScheduler.step), the join
and the y1 first tokens. Its other records (new, import, hint, cancels of announced or queued requests, and the
cancels of running requests, which leave the composition at once) are applied in `_late`, after N + 1's finishes, as
the synchronous loop applies them; admission (bookkeeping only: the async hand-off's rounds start a step later) and
the round plan follow them. So every scheduler and engine call happens in the synchronous loop's order (allocator
releases and allocations included), apart from commuting ones; service/tests/test_pd_lookahead.py replays j243's
decode trace through both loops on the fake decode engine and compares every engine call and frontend event.

Enabled by `lookahead_source` when the decode engine runs the device chain (EngineConfig.decode_chain), has the
lookahead halves (Engine.decode_prepare / decode_launch / decode_complete) and the async hand-off is on (otherwise
the synchronous loop, PDDecodeScheduler.step). Start-up: `run_self_test` runs Engine.lookahead_self_test before ready
(a mismatch fails start-up, so every rank serves the same loop).

"""

from __future__ import annotations

import collections
import random
import time
from types import SimpleNamespace

from .pd_decode_sched import _pcts
from .scheduler import StepInfo, clip

LOOKAHEAD_API = ("decode_prepare", "decode_launch", "decode_complete")
def engine_can(eng) -> bool:
    """The engine runs the MTP decode step as the device chain and has the lookahead halves."""
    ecfg = eng.ecfg
    return (getattr(ecfg, "decode_chain", None) is not None and getattr(ecfg, "mtp_k", 0) > 0
            and all(hasattr(eng, m) for m in LOOKAHEAD_API))


def enabled(eng, async_handoff: bool) -> bool:
    """Whether the decode role serves the lookahead loop (the same answer on every rank: configuration only)."""
    return async_handoff and engine_can(eng)


def lookahead_source(sched):
    """The lookahead source for a decode scheduler, or None (the synchronous loop)."""
    if not enabled(sched.eng, sched.stager is not None):
        return None
    return PDDecodeLookahead(sched)


def run_self_test(eng, log=print) -> dict:
    """Engine.lookahead_self_test (a mismatch raises, the rank refuses to serve). Returns the ready-info entry."""
    t0 = time.perf_counter()
    rep = eng.lookahead_self_test(log=log)
    out = dict(ok=True, mode="gate", s=round(time.perf_counter() - t0, 1),
               prep=rep.get("prep"), steps=rep.get("steps"), sync_equal=rep.get("sync_equal"))
    if rep.get("own_first"):  # plan 141: its lookahead pass ran own-group-first (a pass that never deferred: raise)
        out.update(own_first=True, own_first_deferred=rep.get("own_first_deferred"))
        if not rep.get("own_first_deferred"):
            raise RuntimeError(f"plan 141 own-first: the lookahead self-test's read-backs never deferred ({out})")
    return out


class Plan:
    """One scheduled step: its composition, what its schedule captured, and its launch / read-back state."""
    __slots__ = ("step", "token_dep", "ts", "t_x", "n_records", "late", "gone", "dead", "joined", "first", "y1_done",
                 "dec", "has_dec", "live", "groups", "prep", "umemo", "h", "rnd", "rd", "imported", "n_cancelled",
                 "out", "finished", "info", "launches0", "launches_s", "launches_e", "fl_snap", "read_toks", "fwds",
                 "t_start", "t_launch0", "t_launch1", "t_read0", "t_read1", "t_side0", "rung_b")

    def __init__(self, step: int):
        self.step = step
        self.token_dep = False  # never: a request a step finishes rides the next one as a dead row
        self.ts = self.t_x = self.t_start = 0.0
        self.n_records = self.launches0 = self.launches_s = self.launches_e = self.n_cancelled = 0
        self.late, self.gone, self.dead, self.joined, self.first, self.y1_done = [], set(), [], [], [], []
        self.dec, self.live, self.groups, self.imported, self.out, self.finished = [], [], [], [], [], []
        self.has_dec = False
        self.prep = self.umemo = self.h = self.rnd = self.rd = self.info = self.fwds = None
        self.fl_snap = self.read_toks = None
        self.t_launch0 = self.t_launch1 = self.t_read0 = self.t_read1 = self.t_side0 = 0.0
        self.rung_b = None  # plan 100: the rung prepare_step peeked (the launch commits its own: decode_rungs.py)


class PDDecodeLookahead:
    """step_loop.run_lookahead's eight hooks over a PDDecodeScheduler (module docstring)."""

    book_after_exchange = True  # exchange before chip-local st.issue() to avoid 28-rank gloo stalls

    def __init__(self, sched):
        assert sched.stager is not None, "the lookahead loop serves the async hand-off only"
        self.sc = sched
        self.eng = sched.eng
        self.L = sched.L
        self.overlap = dict(ahead=0, fallback=0)
        self.inflight = None  # the launched plan whose ids are not read back yet
        self.dead_rids: set = set()  # finished by the last read-back: dropped from the next launch
        self.last_launch = None
        self._ucache: dict[int, dict[int, float]] = {}  # persistent per-rid sampling uniforms (incremental advance)
        self.counters = dict(plans=0, dead_rows=0, all_dead_steps=0, deferred_cancels=0, early_cancels=0)
        self.samples = {k: collections.deque(maxlen=4096) for k in (
            "period_ms", "launch_ms", "wait_ms", "serial_ms", "late_ms", "side_ms", "schedule_ms",
            "exch_ms", "book_ms", "prep_ms", "bg_ms")}

    def record_side(self, name: str, ms: float) -> None:
        """Record a sub-timer inside `side_ms` (`exch_ms`, `book_ms`, `prep_ms`, `bg_ms`)."""
        q = self.samples.get(name)
        if q is not None:
            q.append(ms)

    # ------------------------------------------------------------------------------------------ hooks
    def idle(self) -> bool:
        return self.sc.idle()

    def schedule_step(self, records):
        """What the step's composition needs, while the previous step runs: the step number, the cancels of importing
        requests, the join and its y1 first tokens; the other records wait for `_late`."""
        sc = self.sc
        t_start = time.perf_counter()
        sc.step_no += 1
        p = Plan(sc.step_no)
        p.t_start = t_start
        inflight = set() if self.inflight is None else {s.rid for d in self.inflight.live for s in d}
        early = []
        for rec in records:
            s = sc.live.get(rec.get("rid")) if rec.get("op") == "cancel" else None
            if s is not None and s.state == "importing":
                early.append(rec)
            else:
                p.late.append(rec)
                if s is not None and s.state == "running":
                    assert s.rid in inflight, (s.rid, "a running request outside the step in flight")
                    p.gone.add(s.rid)
        if early:
            sc.apply(early)  # importing -> dead: released and acked after this step's read-back
        self.counters["early_cancels"] += len(early)
        self.counters["deferred_cancels"] += len(p.gone)
        p.dead, sc.dead = sc.dead, []
        t_i = time.perf_counter()
        joined = sc._join()
        first, done = [], []
        for s in joined:
            if s.imp.get("emit_y1", True):
                toks, reason = clip(s, [s.imp["y1"]])
            else:  # the router streamed y1 at prefill end
                s.n_out = 1
                toks, reason = [], ("eos" if (not s.ignore_eos and s.imp["y1"] in s.eos) else
                                    ("length" if s.n_out >= s.max_new else None))
            s.out.extend([s.imp["y1"]])
            first.append((s.rid, toks, reason))
            if reason is not None:
                done.append(s)
        sc.counters["first_tokens"] += len(joined)
        sc.wall["imports"] += time.perf_counter() - t_i
        p.joined, p.first, p.y1_done = joined, first, done
        out = {s.rid for s in done} | p.gone
        p.dec = [[s for s in sc.running[g] if s.rid not in out] for g in range(sc.G)]
        p.has_dec = any(p.dec)
        nothing = not (records or p.has_dec or joined or p.dead or any(sc.queue) or any(sc.importing))
        sc.wall["sched"] += time.perf_counter() - t_start
        self.samples["schedule_ms"].append(1e3 * (time.perf_counter() - t_start))
        if nothing:  # PDDecodeScheduler.step would issue an empty round and retire nothing
            return None, []
        self.counters["plans"] += 1
        return p, []

    def prepare_step(self, p: Plan) -> None:
        """p's static inputs (block tables, slots, MoE masks) and its rows' sampling uniforms, while the step in
        flight runs."""
        if not p.has_dec:
            return
        L, inf = self.L, self.inflight
        pend = set() if inf is None else {id(s.req) for d in inf.live for s in d}
        ru = getattr(self.sc, "rungs", None)  # plan 100's DecodeRungs; None: off (a stand-in scheduler has none)
        if ru is None:
            p.prep = self.eng.decode_prepare([[s.req for s in d] for d in p.dec], pending=pend)
        else:  # plan 100: the rung this step launches at, unless a row of the step in flight finishes (dead rows)
            p.rung_b = ru.peek(max(len(d) for d in p.dec))
            p.prep = self.eng.decode_prepare([[s.req for s in d] for d in p.dec], pending=pend, B=p.rung_b)
        sc = self.sc
        ucache = self._ucache
        own_only = bool(getattr(self.eng, "_own_sampling_only", False))
        groups = (p.dec[self.eng.own],) if own_only else p.dec
        memo = {}
        live_rids = set()
        for d in groups:
            for s in d:
                if s.temperature > 0.0:  # output indices n_out .. n_out + 2L - 1 cover the launch's n_out + L rows
                    rid = s.rid
                    live_rids.add(rid)
                    lo, hi = s.n_out, s.n_out + 2 * L
                    m = ucache.get(rid)
                    if m is None:
                        m = {}
                        ucache[rid] = m
                    elif len(m) > 2 * L:
                        m = {i: v for i, v in m.items() if i >= lo}
                        ucache[rid] = m
                    key = sc._key(s)
                    for i in range(lo, hi):
                        if i not in m:
                            m[i] = random.Random(f"{key}:{i}").random()
                    memo[rid] = m
        if len(ucache) > len(live_rids) + 64:
            for dead_rid in [r for r in ucache if r not in live_rids]:
                del ucache[dead_rid]
        p.umemo = memo

    def _sampling(self, s, memo):
        """PDDecodeScheduler.sampling_rows(s), from the prepared uniforms where they cover it."""
        if s.temperature <= 0.0:
            return None
        m = memo.get(s.rid) if memo else None
        key = self.sc._key(s)
        return [(s.temperature, s.top_k, s.top_p,
                 m[i] if m is not None and i in m else random.Random(f"{key}:{i}").random())
                for i in range(s.n_out, s.n_out + self.L)]

    def launch_step(self, p: Plan, side, flush) -> None:
        sc, eng = self.sc, self.eng
        p.info = StepInfo()
        p.t_launch0 = p.info.t_exec = time.perf_counter()
        p.launches0 = eng.launches if sc.trace else 0
        if p.has_dec:
            dead = self.dead_rids
            if dead:
                p.live = [[s for s in d if s.rid not in dead] for d in p.dec]
                self.counters["dead_rows"] += sum(map(len, p.dec)) - sum(map(len, p.live))
                if not any(p.live):  # every composed row finished in the step before
                    self.counters["all_dead_steps"] += 1
                    p.has_dec = False
            else:
                p.live = p.dec
        if p.has_dec:
            fl = getattr(eng, "flight", None)
            if fl is not None:
                fl.step(p.step, "decode")
            sc.counters["steps"] += 1
            if not getattr(eng, "_decode_begin_checks_writable", False):
                for g in range(sc.G):
                    al = eng.alloc(g)
                    for s in p.live[g]:
                        al.assert_writable(s.req, s.req.seq_len, s.req.seq_len + sc.span)
            if getattr(eng, "_own_sampling_only", False):
                own = eng.own
                samp_all = [None] * sc.G
                samp_all[own] = [self._sampling(s, p.umemo) for s in p.live[own]]
                kw = dict(sampling=samp_all)
            else:
                kw = dict(sampling=[[self._sampling(s, p.umemo) for s in d] for d in p.live])
            if sc.syn is not None:  # a debug "accept": "real" request keeps exact acceptance (None)
                plan_syn = sc.syn.plan
                kw["accept"] = [[None if s.real else plan_syn() for s in d] for d in p.live]
            ru = getattr(sc, "rungs", None)
            if ru is not None:  # plan 100: the pool's rung, committed on the live rows (PDDecodeScheduler.step's)
                kw["B"] = ru.step(max(len(d) for d in p.live))
                if p.rung_b is not None and p.rung_b != kw["B"]:
                    ru.counters["repicks"] += 1  # prepared at another B: a prep miss
            p.launches_s = eng.launches
            p.h = eng.decode_launch([[s.req for s in d] for d in p.live], prep=p.prep, **kw)
            sc.counters["decode_steps"] += 1
            self.inflight = p
            p.t_launch1 = time.perf_counter()
            if self.last_launch is not None:
                self.samples["period_ms"].append(1e3 * (p.t_launch1 - self.last_launch))
            self.last_launch = p.t_launch1
            self.samples["launch_ms"].append(1e3 * (p.t_launch1 - p.t_launch0))
            # Group summary + flight note moved after decode_launch (s.req.seq_len is unchanged until decode_complete).
            p.groups = [[len(d), len(d) * self.L, max((s.req.seq_len for s in d), default=0)] for d in p.live]
            if fl is not None:
                fl.stage("decode", "reqs " + ",".join(str(x[0]) for x in p.groups) + " ctx " +
                         ",".join(str(x[2]) for x in p.groups))
        else:
            p.live = [[] for _ in range(sc.G)]
            self.last_launch = None
        p.prep = p.umemo = None
        flush()  # the previous step's device-handle drop, deferred bookkeeping, retire, tokens and finishes
        t1 = time.perf_counter()
        self._late(p)
        t2 = time.perf_counter()
        self.samples["late_ms"].append(1e3 * (t2 - t1))
        p.t_side0 = time.perf_counter()
        side(p)
        self.samples["side_ms"].append(1e3 * (time.perf_counter() - p.t_side0))

    def _late(self, p: Plan) -> None:
        """PDDecodeScheduler.step's record application, admission, y1 finishes and round plan, after the previous
        step's finishes (the synchronous loop's order; the composition was fixed at the schedule)."""
        sc = self.sc
        t0 = time.perf_counter()
        announced, cancelled = sc.apply(p.late) if p.late else ([], [])
        imported = sc.admit()  # bookkeeping only: the rounds start with this step's
        sc.wall["imports"] += time.perf_counter() - t0
        p.n_cancelled = len(cancelled)
        if sc.emit is not None and (announced or cancelled):
            t = sc.clock()
            if announced:
                sc.emit("announced", announced, t)
            if cancelled:
                sc.emit("cancelled", cancelled, t)
        for s in p.y1_done:
            sc._finish(s)
        p.rnd = sc._plan_round()
        sc._prefetch_round(p.rnd, step_no=p.step)
        p.imported = imported
        if not p.has_dec and (imported or p.joined):
            sc.counters["import_steps"] += 1
        p.late = None

    def book_step(self, p: Plan) -> None:
        """p's import round: the importing chip's cores, queued behind p's regions; then kick off background
        HostPlane pre-packing of step p + 1's round into idle host slot (p.step + 1) % 3 while p runs on device."""
        sc = self.sc
        sc._issue(p.rnd, step_no=p.step)
        p.rd = sc._round
        sc._prefetch_next(step_no=p.step + 1)

    def readback_step(self, p: Plan) -> None:
        """p's one read-back and commit plus ONLY the launch-critical clip/finish/syn-settle path.
        Non-launch-critical work (`p.h = None` device-tensor release, `s.out.extend`, spec/counter/sample updates,
        `_trace_step`) is deferred to `finish_step` right after the next step's `decode_launch` returns."""
        sc, eng = self.sc, self.eng
        if not p.has_dec:
            return
        eng.forwards = []
        p.t_read0 = time.perf_counter()
        res = eng.decode_complete(p.h)
        p.t_read1 = time.perf_counter()
        # Keep p.h alive across next launch_step so freeing its region outputs runs in finish_step under the device.
        self.inflight = None
        p.fwds = eng.forwards
        p.launches_e = eng.launches
        fl = getattr(eng, "flight", None)
        if fl is not None:
            fs = fl.s
            p.fl_snap = (fs.B, fs.C, bytes(fs.region), bytes(fs.wait))
        out, finished, dead_rids = [], [], set()
        syn = sc.syn
        committed_syn = [] if syn is not None else None
        read_toks = []
        for g in range(sc.G):
            lg = p.live[g]
            if not lg:
                read_toks.append(())
                continue
            rt_g = []
            for s, toks in zip(lg, res[g]):
                toks, reason = clip(s, toks)
                if committed_syn is not None and not s.real:
                    committed_syn.append(len(toks))
                out.append((s.rid, toks, reason))
                rt_g.append((s, toks))
                if reason is not None:
                    finished.append(s)
                    dead_rids.add(s.rid)
            read_toks.append(rt_g)
        if syn is not None:
            syn.settle(committed_syn)
        p.out, p.finished, p.read_toks = out, finished, read_toks
        self.dead_rids = dead_rids

    def _finish_readback(self, p: Plan) -> None:
        """Complete p's deferred non-launch-critical readback bookkeeping (runs in `finish_step` while N+1 executes)."""
        sc = self.sc
        read_toks = p.read_toks
        p.read_toks = None
        emitted = 0
        n_verify = 0
        syn_is_none = sc.syn is None
        for g, rt_g in enumerate(read_toks or ()):
            if not rt_g:
                continue
            sg = sc.spec_g[g]
            g_ver = len(rt_g)
            g_com = 0
            g_rver = 0
            g_rcom = 0
            for s, toks in rt_g:
                s.out.extend(toks)
                nt = len(toks)
                g_com += nt
                if syn_is_none or s.real:
                    g_rver += 1
                    g_rcom += nt
            sg["verify_steps"] += g_ver
            sg["committed_tokens"] += g_com
            sg["real_verify_steps"] += g_rver
            sg["real_committed_tokens"] += g_rcom
            n_verify += g_ver
            emitted += g_com
        sp = sc.spec
        sp["verify_steps"] += n_verify
        sp["committed_tokens"] += emitted
        sp["drafted_tokens"] += sc.k * n_verify
        sc.counters["generation_tokens"] += emitted
        p.info.emitted, p.info.finished = emitted, len(p.finished)
        self.samples["wait_ms"].append(1e3 * (p.t_read1 - p.t_read0))
        dec_ms = 1e3 * (p.t_read1 - p.t_launch0)  # launch + the host work under it + the read-back
        sc.samples["decode_step_ms"].append(dec_ms)
        sc.wall["decode"] += p.t_read1 - p.t_launch0
        if p.rd is not None:
            p.rd["decode_ms"] = round(dec_ms, 3)
            sc.samples["decode_step_ms_staged" if p.rd["own_bytes"] else "decode_step_ms_unstaged"].append(dec_ms)
        if hasattr(sc, "_trace_step"):
            snap = p.fl_snap
            p.fl_snap = None
            fl_arg = (SimpleNamespace(s=SimpleNamespace(B=snap[0], C=snap[1], region=snap[2], wait=snap[3]))
                      if snap is not None else getattr(self.eng, "flight", None))
            saved_no, saved_rd = sc.step_no, sc._round
            sc.step_no, sc._round = p.step, p.rd
            try:
                sc._trace_step(p.groups, p.fwds, p.launches_e - p.launches_s, len(p.imported), len(p.joined),
                               len(p.finished), p.t_start, p.t_launch0, p.t_read1, fl_arg)
            finally:
                sc.step_no, sc._round = saved_no, saved_rd

    def finish_step(self, p: Plan, on_step) -> None:
        """After p's read-back, while its successor runs: drop p's device handle, finish deferred readback bookkeeping,
        then p's join barrier, imported acks, first tokens and dead acks, then its tokens and finishes."""
        sc = self.sc
        t0 = time.perf_counter()
        if p.has_dec and self.eng.__dict__.get("_own_first_rest") is not None:
            # plan 141 own-first: no launch ran the read-back's deferred commits (the next step had no live row,
            # or a token-dependent step): they precede its tokens, retire and finishes
            self.eng.commit_rest()
        p.h = None  # free previous step's region outputs now that the next step is already running on device
        if p.has_dec and p.read_toks is not None:
            self._finish_readback(p)
        saved, sc.step_no = sc.step_no, p.step  # retention recency stamps: the finishing step's
        try:
            sc._retire(p.joined, p.first, decoded=p.has_dec, dead=p.dead, rd=p.rd)
            if p.has_dec and sc.emit is not None:
                sc.emit("tokens", p.out, sc.clock())
            for s in p.finished:
                sc._finish(s)
        finally:
            sc.step_no = saved
        self.dead_rids = set()
        if p.has_dec:
            self.samples["serial_ms"].append(1e3 * (time.perf_counter() - t0))
        if on_step is not None:
            info = p.info
            info.t_end = p.t_read1 or time.perf_counter()
            info.n_dec, info.n_pre = [len(d) for d in p.live], [0] * sc.G
            info.admitted, info.cancelled = len(p.imported), p.n_cancelled
            info.launches = self.eng.launches - p.launches0 if sc.trace else 0
            info.forwards = p.fwds if sc.trace else None
            on_step(info if p.has_dec else None, p.ts, p.t_x, p.n_records)

    def emit_events(self, events) -> None:
        """Unused: the schedule emits nothing (its frontend events are `_late`'s and `_retire`'s)."""
        assert not events, events

    def stats(self) -> dict:
        st = dict(getattr(self.eng, "lookahead_stats", None) or {})
        out = dict(on=True, overlap=dict(self.overlap), counters=dict(self.counters), prepare=st,
                   latency_ms={k: _pcts(list(v)) for k, v in self.samples.items()})
        ofs = self.eng.__dict__.get("own_first_stats")  # plan 141 own-first: read-backs deferred / in order
        if ofs is not None:
            out["own_first"] = dict(ofs)
        return out


def serve(src: PDDecodeLookahead, exchange, background=None, stop=None) -> None:
    """pd_rank's decode loop under the lookahead (step_loop.run_lookahead; background() once per step, under the
    device)."""
    from .step_loop import run_lookahead

    run_lookahead(src, exchange, background=background, stop=stop)
