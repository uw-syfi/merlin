"""The prefill pools' replicated scheduler (plan 57, `PDPrefillScheduler`): AgentXScheduler's admission, prefix trie,
snapshots, host tier and isolation fan-out logic, unchanged (subclass), on plan 48's window engine
(PD_PREFILL_4C_MTP), with no decode.

- **Records** (broadcast by the leader, applied by every rank at the step boundary, pd_runtime.py): `new` (the
  frontend's record, forwarded unchanged by the router: the prefill reserves the prompt only, max_new is the decode
  pool's), `cancel`, and `export(rid, c0, offset, nbytes)` (the router's order: write the request's hand-off record
  of [c0, c1) into arena extent `offset` of every TP rank's arena).
- **Composition** (`compose_windows`): per DP group (chip) W = T / prefill_window windows (4 x 512 rows); the running
  prefilling requests in admission (FIFO) order fill them with segments: a segment is min(rows left in the step,
  tokens to the request's next cut point) and spans consecutive windows (full windows except its last: plan 48's
  chaining rule for nki_wy). A segment never crosses a cut point, so the snapshot candidates of AgentXScheduler
  (S, S - 2,048, S - 512) are taken exactly as in the colocated replica. `follow[rid]` = the next prompt token of a
  request whose prompt continues after the step (EngineConfig.pd_mtp: its MTP row takes it), `sampling[rid]` = the
  output-0 sampling tuple of a request whose prompt ends in the step (y1 is sampled on device; the decode pool
  continues the request's uniforms at output index 1). One `Engine.prefill_windows` call per step.
- **Ready.** A request whose prompt is done holds its slot and blocks (it stays in `running`, so max_num_seqs and the
  slot accounting see it) and the leader emits `prefilled` [(rid, group, c1, y1, drafts, cached)]: y1 = r.next_tok, drafts
  = r.drafts ([d1] with pd_mtp). It never decodes here.
- **Export** at the next step boundary after the router's `export` record, before admission: every rank calls
  `exporter(seq, record)` (pd_rank.py: the request's group's cores run Engine.export_request and pack the pd_record
  into their arena at the extent), then `sync()` (the pool's gloo barrier: every core's bytes are in its arena), then
  the request is released (its snapshot entries stay in the trie: the session's home) and the leader emits
  `exported` [(rid, ok, bytes)]. A cancelled ready request drops its pending export (the leader acks `cancelled`; the
  router frees the extent on that ack, never earlier).
- **Async export** (FLASHNEXT_PD_ASYNC_HANDOFF=1: `exporter_async`, pd_rank.AsyncExport): at the boundary the export
  orders only launch their gathers (Engine.export_request_begin; while at most exporter_async.max_chunks 64-block
  chunks per core are in flight in the step: the rest run synchronously as above); the readback and the arena pack
  run inside this step's prefill_windows (between=: after its launches, before its readback), or alone without a
  step. The requests keep their blocks and slot through the step; after its readback `sync()`, then they are released
  and the leader emits `exported` (one step later than the synchronous export's, off the pool's critical path).
- **Idle.** With only ready requests waiting for their export orders the scheduler is idle (the leader then waits on
  its inbox instead of spinning on empty steps).
- **Step trace** (stats `step_trace`: the last TRACE_STATS of a TRACE_KEEP ring, one dict per carrying step, keys in
  TRACE_FIELDS; new keys may be added): rows, segments, distinct requests and windows used; the deepest and shallowest
  segment end (ctx_max / ctx_min) and the step's context bucket (one per step, from ctx_max: Engine.prefill_windows);
  step_ms (prefill_windows), sched_ms (the boundary's host work: records, admission, composition) and export_ms (the
  boundary's exports: sync, or the async launches) apart; the host tier's spill / restore blocks and tokens over the
  boundary (admission evicts and restores). The job driver persists every /state sample, so the trace survives a
  cancelled or hung job. wall["sched"] excludes the export wall (it used to include it). Also per step: the engine's
  bucket C and per chip [segments, live rows, deepest end]; prefill_windows' wall split into the input build before
  the first launch, the target and MTP forwards' launch and readback wait (Engine.forwards) and the async export's
  in-step work; the after-chunk bookkeeping and its snapshots' duplicate check / eviction (host spill included) /
  engine snapshot / trie insert; the rank's process CPU and GC pauses (gc.callbacks).
- **Rank spread** (stats `rank_spread`): every RANK_GATHER_EVERY carrying steps one gloo all_gather of every rank's
  per-step rows (prefill_windows wall, step wall, CPU, GC): per step the min / median / max wall over the pool's ranks
  and the slowest rank.
- **Region timeline** (stats `region_trace`, one step in REGION_TRACE_EVERY, FLASHNEXT_PD_REGION_TRACE_EVERY): the
  leader's per-region launch start / end and wait start / end in ms from the prefill_windows call (Engine.
  region_trace).
- **Profile** (record op `profile`, sent once by the router on the driver's trigger: pd_runtime.PROFILE_TRIGGER_ENV):
  every rank starts its NRT system profile (pd_rank.NrtProfiler: system_profile only) at the same carrying step, runs
  `steps` steps, stops it (also when a profiled step raises) and writes its launch record and step marks
  (analyze_rank's `rec` / `marks`) beside the profile; once per lifetime, a failure is logged, never raised. The pool
  stalls for the start and the stop (trace: the profiled steps' fields `profile`; stats `profile`: start_ms /
  stop_ms).
"""

from __future__ import annotations

import collections
import gc
import json
import os
import statistics
import time
from pathlib import Path

from .agentx_scheduler import NEAR_END, AgentXScheduler
from .prefix_cache import BLOCK
from .pd_decode_sched import _pcts
from .scheduler import StepInfo

TRACE_KEEP = 512   # carrying steps kept by the scheduler
TRACE_STATS = 128  # the last of them in each stats() (the leader pushes stats every 0.5 s; /state is read every 10 s)
TRACE_FIELDS = ("step", "t", "rows", "segs", "reqs", "windows", "ctx_max", "ctx_min", "bucket", "step_ms", "sched_ms",
                "export_ms", "exports", "admitted", "ready", "spill_blocks", "spill_tokens", "restores",
                "restore_tokens",
                # the engine's context bucket C; per chip (DP group) [segments, live rows, deepest segment end]
                "C", "chips",
                # prefill_windows wall, its input build before the first launch, the target and MTP forwards' launch
                # and readback wait (Engine.forwards), the async export's in-step read / pack (between=)
                "pw_ms", "build_ms", "tgt_launch_ms", "tgt_wait_ms", "mtp_launch_ms", "mtp_wait_ms", "between_ms",
                # the step's after-chunk bookkeeping and its snapshots' parts (AgentXScheduler.chunk_wall)
                "ac_ms", "ac_find_ms", "ac_evict_ms", "ac_snapshot_ms", "ac_insert_ms",
                # this rank's process CPU over the step (boundary included) and its GC pauses since the last step
                "cpu_ms", "gc_n", "gc_ms", "gc_max_ms",
                # the one-shot NRT system profile's state at this step (None outside it)
                "profile")
# one step in REGION_TRACE_EVERY (0: never): the leader's per-region launch start / end and wait start / end
REGION_TRACE_EVERY = int(os.environ.get("FLASHNEXT_PD_REGION_TRACE_EVERY", "") or 50)
RANK_GATHER_EVERY = 16  # carrying steps per gather of every rank's rows (one gloo all_gather of 16 x 7 floats)
RANK_FIELDS = ("step", "pw_ms", "step_ms", "cpu_ms", "gc_n", "gc_ms", "gc_max_ms")
PROFILE_STEPS_MAX = 64


class GcMeter:
    """The process's GC pauses (gc.callbacks): count, total and max seconds since the last take(). One per process."""

    _inst = None

    def __init__(self):
        self.n, self.total, self.max, self.t = 0, 0.0, 0.0, None
        gc.callbacks.append(self._cb)

    @classmethod
    def get(cls) -> "GcMeter":
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def _cb(self, phase, info) -> None:
        if phase == "start":
            self.t = time.perf_counter()
        elif self.t is not None:
            d, self.t = time.perf_counter() - self.t, None
            self.n += 1
            self.total += d
            self.max = max(self.max, d)

    def take(self) -> tuple:
        out = (self.n, self.total, self.max)
        self.n, self.total, self.max = 0, 0.0, 0.0
        return out


def _ms(t: float) -> float:
    return round(1e3 * t, 3)


def _r(x):
    return None if x is None else round(x, 3)


class PDPrefillScheduler(AgentXScheduler):
    def __init__(self, eng, ecfg, *, profile, max_num_seqs: int, max_batch_tokens: int, block: int = BLOCK,
                 emit=None, trace: bool = False, clock=time.time, near_end=NEAR_END, exporter=None, sync=None,
                 exporter_async=None, gather=None, profiler=None, rank: int = 0, log=None):
        super().__init__(eng, ecfg, profile=profile, max_num_seqs=max_num_seqs, max_batch_tokens=max_batch_tokens,
                         block=block, emit=emit, trace=trace, clock=clock, near_end=near_end)
        assert ecfg.prefill_varlen == "window", "the P/D prefill pool runs plan 48's window engine"
        self.max_seqs = max_num_seqs  # no decode batch here: the decode buckets do not bound the running set
        self.window = ecfg.prefill_window
        self.T = max(profile.prefill_buckets)
        self.W = self.T // self.window
        assert self.W * self.window == self.T, (self.T, self.window)
        self.mtp = bool(getattr(ecfg, "pd_mtp", False))
        self.exporter, self.sync = exporter, sync
        self.exporter_async = exporter_async
        self.async_export = None
        if exporter_async is not None:  # per prefill step with async exports: the read/pack inside it vs its time
            self.async_export = dict(samples={k: collections.deque(maxlen=4096) for k in (
                "launch_ms", "finish_ms", "step_ms", "barrier_ms")}, trace=collections.deque(maxlen=512),
                exports=0, sync_exports=0)
        self.ready: dict[int, object] = {}  # rid -> Seq: prompt done, held for its export
        self.exports: list[dict] = []  # export records waiting for the step boundary
        self.counters.update(ready=0, exports=0, export_bytes=0, export_steps=0, windows=0, windows_used=0,
                             window_rows=0)
        self.wall.update(export=0.0)
        self.step_trace = collections.deque(maxlen=TRACE_KEEP)
        self.rank, self.log = rank, log or (lambda *_: None)
        self.gc = GcMeter.get()
        # every rank's RANK_FIELDS rows, gathered every RANK_GATHER_EVERY carrying steps: gather(rows) -> one list of
        # rows per rank (pd_rank: the pool's gloo all_gather); None: this rank's rows only
        self.gather = gather
        self.rank_rows: list = []
        self.rank_spread = collections.deque(maxlen=TRACE_KEEP)
        self.region_every = REGION_TRACE_EVERY
        self.region_trace = None  # the latest sampled step's region timeline
        # the one NRT system profile of this lifetime (record op "profile"): profiler.start(root) / stop()
        self.profiler = profiler
        self.prof = None
        self._prof_rec = self._prof_marks = None
        self._progress_saved = None

    def _host_counts(self) -> tuple:
        """(spilled blocks, spilled tokens, restores, restored tokens) over the groups' host tiers."""
        out = [0, 0, 0, 0]
        for tr in self.tries:
            h = getattr(tr, "host", None)
            if h is not None:
                c = h.counters
                out[0] += c["host_spilled_blocks"]
                out[1] += c["host_spilled_tokens"]
                out[2] += c["host_restores"]
                out[3] += c["host_restored_tokens"]
        return tuple(out)

    # ------------------------------------------------------------------------------------------ records
    def apply(self, records) -> list[int]:
        base = []
        for rec in records:
            op = rec["op"]
            if op == "export":
                self.exports.append(rec)
            elif op == "new":
                base.append(dict(rec, max_new=0))  # the prefill reserves the prompt only
            elif op == "cancel":
                base.append(rec)
            elif op == "profile":
                self._profile_request(rec)
            else:
                raise ValueError(f"prefill pool: unexpected record op {op!r}")
        cancelled = super().apply(base)
        if cancelled:
            gone = set(cancelled)
            for rid in gone:
                self.ready.pop(rid, None)
            self.exports = [e for e in self.exports if e["rid"] not in gone]
        return cancelled

    def idle(self) -> bool:
        return (not self.waiting and not self.exports
                and not any(s.in_prefill for run in self.running for s in run))

    # ------------------------------------------------------------------------------------------ exports
    def _take_ready(self, rec):
        s = self.ready.pop(rec["rid"], None)
        if s is None:
            raise ValueError(f"export order for request {rec['rid']}, which is not ready on this pool")
        if not 0 <= rec["c0"] < len(s.prompt) or rec["c0"] % BLOCK:
            raise ValueError(f"export of request {s.rid} from c0={rec['c0']} (prompt {len(s.prompt)})")
        return s

    def run_exports(self) -> list:
        """Execute the pending export orders (every rank), then release the requests. Returns [(rid, ok, bytes)].
        With exporter_async: only the orders beyond its chunk budget (the rest: begin_exports)."""
        if not self.exports:
            return []
        recs = self.exports
        if self.exporter_async is not None:
            ax, budget, recs, rest = self.exporter_async, self.exporter_async.max_chunks, [], []
            for rec in self.exports:  # the replicated order: every rank splits the same way
                n = ax.chunks(rec["c0"], len(self.live[rec["rid"]].prompt)) if rec["rid"] in self.live else 0
                if n <= budget:
                    budget -= n
                    rest.append(rec)
                else:
                    recs.append(rec)
            self.exports = rest
            self.async_export["sync_exports"] += len(recs)
            if not recs:
                return []
        t0 = time.perf_counter()
        done = []
        for rec in recs:
            s = self._take_ready(rec)
            n = self.exporter(s, rec) if self.exporter is not None else None
            done.append((s, n))
        if self.exporter_async is None:
            self.exports = []
        if self.sync is not None:
            self.sync()  # every core of the pool has written its record
        out = self._release_exported(done)
        self.wall["export"] += time.perf_counter() - t0
        return out

    def _release_exported(self, done) -> list:
        out = []
        for s, n in done:
            self.running[s.group].remove(s)
            self.eng.release(s.req)
            del self.live[s.rid]
            out.append((s.rid, True, n))
        c = self.counters
        c["exports"] += len(done)
        c["export_steps"] += 1
        c["finished"] += len(done)
        c["export_bytes"] += sum(n or 0 for _, n in done)
        return out

    def begin_exports(self) -> list:
        """Async: launch the remaining export orders' gathers (every rank: the exporting group's cores launch)."""
        if not self.exports:
            return []
        t0 = time.perf_counter()
        begun = []
        for rec in self.exports:
            s = self._take_ready(rec)
            begun.append([s, rec, self.exporter_async.begin(s, rec), None])
        self.exports = []
        ms = 1e3 * (time.perf_counter() - t0)
        self.wall["export"] += ms / 1e3
        self.async_export["samples"]["launch_ms"].append(ms)
        self._ax = dict(step=self.step_no, exports=len(begun), launch_ms=round(ms, 3))
        return begun

    def finish_exports(self, begun) -> None:
        """Async: read the gathers back and pack the records (inside the step, or alone)."""
        t0 = time.perf_counter()
        for b in begun:
            b[3] = self.exporter_async.finish(b[0], b[1], b[2])
            b[2] = None
        ms = 1e3 * (time.perf_counter() - t0)
        self._ax.update(finish_ms=round(ms, 3), bytes=sum(b[3] or 0 for b in begun))
        self.async_export["samples"]["finish_ms"].append(ms)

    def retire_exports(self, begun, step_ms) -> list:
        """Async: after the step's readback, barrier, then release the exported requests."""
        t0 = time.perf_counter()
        if self.sync is not None:
            self.sync()  # every core of the pool has written its record
        ms = 1e3 * (time.perf_counter() - t0)
        out = self._release_exported([(b[0], b[3]) for b in begun])
        self.wall["export"] += time.perf_counter() - t0
        ax = self.async_export
        ax["exports"] += len(begun)
        ax["samples"]["barrier_ms"].append(ms)
        if step_ms is not None:
            ax["samples"]["step_ms"].append(step_ms)
        self._ax.update(barrier_ms=round(ms, 3), step_ms=None if step_ms is None else round(step_ms, 3))
        ax["trace"].append(self._ax)
        return out

    # ------------------------------------------------------------------------------------------ composition
    def compose_windows(self):
        """(windows per group, follow {rid: token}, sampling {rid: tuple}, segments [(seq, group, n)])."""
        W, Tw = self.W, self.window
        windows = [[None] * W for _ in range(self.G)]
        follow, sampling, segs = {}, {}, []
        for g in range(self.G):
            w = 0
            for s in self.running[g]:
                if w >= W:
                    break
                if not s.in_prefill:
                    continue
                d = s.done_prompt
                end = s.cuts[0] if s.cuts else len(s.prompt)
                n = min(end - d, (W - w) * Tw)
                assert n > 0, (s.rid, d, end)
                for a in range(d, d + n, Tw):
                    windows[g][w] = (s.req, s.prompt[a:min(a + Tw, d + n)])
                    w += 1
                if d + n < len(s.prompt):
                    follow[s.rid] = s.prompt[d + n]
                else:
                    sampling[s.rid] = self.sampling(s, 0)
                segs.append((s, g, n))
        return windows, follow, sampling, segs

    # ------------------------------------------------------------------------------------------ one step
    def step(self, records) -> StepInfo | None:
        eng, emit = self.eng, self.emit
        t_start = time.perf_counter()
        cpu0 = time.process_time()
        host0 = self._host_counts()
        self.step_no += 1
        cancelled = self.apply(records)
        t_x0 = time.perf_counter()
        exported = self.run_exports()
        begun = self.begin_exports() if self.exporter_async is not None else []
        export_s = time.perf_counter() - t_x0
        n_exports = len(exported) + len(begun)
        admitted = self.admit()
        if emit is not None:
            t = self.clock()
            if cancelled:
                emit("cancelled", cancelled, t)
            if exported:
                emit("exported", exported, t)
            if admitted:
                emit("admit", admitted, t)
        windows, follow, sampling, segs = self.compose_windows()
        if not segs:
            if begun:  # no step to overlap: read back and pack now
                self.finish_exports(begun)
                done = self.retire_exports(begun, None)
                if emit is not None:
                    emit("exported", done, self.clock())
            return None
        c = self.counters
        c["steps"] += 1
        info = StepInfo()
        info.t_exec = time.perf_counter()
        launches0 = eng.launches if self.trace else 0
        eng.forwards = []
        for s, g, n in segs:
            eng.alloc(g).assert_writable(s.req, s.req.seq_len, s.req.seq_len + n)
        kw = dict(follow=follow, sampling=sampling) if self.mtp or sampling else {}
        between_s = [0.0]
        if begun:  # the gathers launched at the boundary are read back and packed while this step runs
            def between():
                t_b = time.perf_counter()
                self.finish_exports(begun)
                between_s[0] += time.perf_counter() - t_b
            kw["between"] = between
        prof = self.prof if self.prof is not None and self.prof["state"] in ("pending", "on") else None
        if prof is not None and prof["state"] == "pending":
            self._profile_start(prof)
        prof_on = prof is not None and prof["state"] == "on"
        regions = self.region_every > 0 and (c["prefill_carrying_steps"] + 1) % self.region_every == 0
        if regions:
            eng.region_trace = []
        t_pw, ns_pw = time.perf_counter(), time.monotonic_ns()
        try:
            eng.prefill_windows(windows, **kw)
        except BaseException:
            if prof_on:  # never leave the profiler running behind a failed step
                self._profile_stop(prof, error="the profiled step raised")
            raise
        finally:
            rtr = eng.region_trace if regions else None
            if regions:
                eng.region_trace = None
        t_pw1 = time.perf_counter()
        c["prefill_steps"] += 1
        if begun:
            done = self.retire_exports(begun, 1e3 * (time.perf_counter() - info.t_exec))
            exported = exported + done
            if emit is not None:
                emit("exported", done, self.clock())
        t = self.clock()
        ready = []
        cw0 = dict(self.chunk_wall)
        t_ac = time.perf_counter()
        for s, g, n in segs:
            s.done_prompt += n
            self._after_chunk(s)
            if not s.in_prefill:
                r = s.req
                assert r.seq_len == len(s.prompt), (s.rid, r.seq_len, len(s.prompt))
                self.ready[s.rid] = s
                ready.append((s.rid, g, len(s.prompt), int(r.next_tok), [int(x) for x in (r.drafts or [])],
                              s.depth))
        ac_s = time.perf_counter() - t_ac
        if ready and emit is not None:
            emit("prefilled", ready, t)
        info.t_end = time.perf_counter()
        c["ready"] += len(ready)
        c["prefill_carrying_steps"] += 1
        rows = sum(n for _, _, n in segs)
        used = sum(it is not None for wins in windows for it in wins)
        c["prefill_tokens"] += rows
        c["window_rows"] += rows
        c["windows"] += self.G * self.W
        c["windows_used"] += used
        self.wall["prefill_carrying"] += info.t_end - info.t_exec
        self.wall["sched"] += info.t_exec - t_start - export_s
        ends = [s.done_prompt for s, _, _ in segs]  # advanced above: each segment's end
        bucket = getattr(eng, "_ctx_bucket", None)
        host1 = self._host_counts()
        chips = [[0, 0, 0] for _ in range(self.G)]
        for s, g, n in segs:
            ch = chips[g]
            ch[0] += 1
            ch[1] += n
            ch[2] = max(ch[2], s.done_prompt)
        fw = {f.get("phase"): f for f in eng.forwards or []}
        tgt, mtp = fw.get("prefill") or {}, fw.get("mtp_prefill") or {}
        cw = self.chunk_wall
        n_gc, gc_s, gc_max = self.gc.take()
        cpu_s = time.process_time() - cpu0
        step_ms, pw_ms = round(1e3 * (info.t_end - info.t_exec), 2), _ms(t_pw1 - t_pw)
        self.step_trace.append(dict(
            step=self.step_no, t=round(t, 3), rows=rows, segs=len(segs), reqs=len({s.rid for s, _, _ in segs}),
            windows=used, ctx_max=max(ends), ctx_min=min(ends), bucket=bucket(max(ends)) if bucket else None,
            step_ms=step_ms,
            sched_ms=round(1e3 * (info.t_exec - t_start - export_s), 2), export_ms=round(1e3 * export_s, 2),
            exports=n_exports, admitted=len(admitted), ready=len(ready), spill_blocks=host1[0] - host0[0],
            spill_tokens=host1[1] - host0[1], restores=host1[2] - host0[2], restore_tokens=host1[3] - host0[3],
            C=tgt.get("C"), chips=chips, pw_ms=pw_ms,
            build_ms=_ms(tgt["t0"] - t_pw) if "t0" in tgt else None,
            tgt_launch_ms=_r(tgt.get("launch_ms")), tgt_wait_ms=_r(tgt.get("wait_ms")),
            mtp_launch_ms=_r(mtp.get("launch_ms")), mtp_wait_ms=_r(mtp.get("wait_ms")), between_ms=_ms(between_s[0]),
            ac_ms=_ms(ac_s), ac_find_ms=_ms(cw["find"] - cw0["find"]), ac_evict_ms=_ms(cw["evict"] - cw0["evict"]),
            ac_snapshot_ms=_ms(cw["snapshot"] - cw0["snapshot"]), ac_insert_ms=_ms(cw["insert"] - cw0["insert"]),
            cpu_ms=_ms(cpu_s), gc_n=n_gc, gc_ms=_ms(gc_s), gc_max_ms=_ms(gc_max),
            profile=prof["state"] if prof is not None else None))
        if rtr is not None:
            self.region_trace = dict(step=self.step_no, pw_ms=pw_ms, C=tgt.get("C"), events=[
                (e[0], e[1], e[2], e[3], _ms(e[4] - t_pw), _ms(e[5] - t_pw)) if e[0] == "R"
                else (e[0], e[1], _ms(e[2] - t_pw), _ms(e[3] - t_pw)) for e in rtr])
        if prof_on and prof["state"] == "on":
            self._prof_marks.append(("step", ns_pw, time.monotonic_ns(), self.step_no))
            prof["done"] += 1
            if prof["done"] >= prof["steps"]:
                self._profile_stop(prof)
        self.rank_rows.append([self.step_no, pw_ms, step_ms, _ms(cpu_s), n_gc, _ms(gc_s), _ms(gc_max)])
        if c["prefill_carrying_steps"] % RANK_GATHER_EVERY == 0:
            self._gather_ranks()
        info.n_dec = [0] * self.G
        info.n_pre = [sum(n for s, gg, n in segs if gg == g) for g in range(self.G)]
        info.emitted = 0
        info.admitted = len(admitted)
        info.cancelled = len(cancelled)
        info.finished = len(exported)
        if self.trace:
            info.launches = eng.launches - launches0
            info.forwards = eng.forwards
        else:
            info.launches, info.forwards = 0, None
        return info

    # ------------------------------------------------------------------------------------------ rank spread
    def _gather_ranks(self) -> None:
        """Every rank's rows of the last RANK_GATHER_EVERY carrying steps (one collective, every rank at the same
        carrying step) -> per step the spread of prefill_windows wall over the pool's ranks, the slowest rank, and
        the worst CPU and GC. Telemetry: a failure is logged and the rows dropped, never raised."""
        rows, self.rank_rows = self.rank_rows, []
        try:
            per = self.gather(rows) if self.gather is not None else [rows]
        except Exception as e:  # noqa: BLE001
            self.log(f"prefill rank gather failed: {type(e).__name__}: {e}")
            return
        for i, row in enumerate(rows):
            vals = [p[i] for p in per]
            walls = [v[1] for v in vals]
            slow = max(range(len(vals)), key=lambda r: walls[r])
            self.rank_spread.append(dict(
                step=int(row[0]), ranks=len(vals), steps_agree=all(int(v[0]) == int(row[0]) for v in vals),
                pw_min=min(walls), pw_med=round(statistics.median(walls), 3), pw_max=walls[slow], slow_rank=slow,
                cpu_med=round(statistics.median(v[3] for v in vals), 3), cpu_max=max(v[3] for v in vals),
                gc_ms_max=max(v[5] for v in vals), gc_pause_max=max(v[6] for v in vals),
                gc_n=int(sum(v[4] for v in vals))))

    # ------------------------------------------------------------------------------------------ profile
    def _profile_request(self, rec) -> None:
        if self.prof is not None:
            self.log(f"prefill profile: request ignored ({self.prof['state']}; one per lifetime)")
            return
        steps = max(1, min(int(rec.get("steps") or 10), PROFILE_STEPS_MAX))
        self.prof = dict(state="pending", steps=steps, dir=rec.get("dir"), done=0, error=None, requested_step=self.step_no,
                         start_step=None, stop_step=None, start_ms=None, stop_ms=None, launches=None, root=None)

    def _profile_start(self, prof) -> None:
        """Every rank, at the same carrying step: start this rank's NRT system profile (pd_rank.NrtProfiler:
        system_profile only) under dir/r<rank> and record each region launch as analyze_rank's `rec`."""
        t = time.perf_counter()
        try:
            if self.profiler is None or not prof["dir"]:
                raise RuntimeError("no profiler on this rank" if self.profiler is None else "no profile dir")
            root = Path(prof["dir"]) / f"r{self.rank}"
            root.mkdir(parents=True, exist_ok=True)
            self.profiler.start(str(root))
        except Exception as e:  # noqa: BLE001 - telemetry never fails the pool
            prof.update(state="failed", error=f"start: {type(e).__name__}: {e}"[:300])
            self.log(f"prefill profile: {prof['error']}; serving continues")
            return
        eng = self.eng
        rec = self._prof_rec = []
        self._prof_marks = []
        self._progress_saved = getattr(eng, "progress", None)
        eng.progress = lambda name: rec.append((time.monotonic_ns(), time.time_ns(), name))
        prof.update(state="on", root=str(root), start_step=self.step_no, start_ms=_ms(time.perf_counter() - t),
                    launches0=getattr(eng, "launches", 0))
        self.log(f"prefill profile: started at step {self.step_no} for {prof['steps']} steps ({prof['start_ms']} ms)")

    def _profile_stop(self, prof, error=None) -> None:
        eng = self.eng
        eng.progress = self._progress_saved
        t = time.perf_counter()
        try:
            self.profiler.stop()
        except Exception as e:  # noqa: BLE001
            error = error or f"stop: {type(e).__name__}: {e}"[:300]
        prof.update(state="failed" if error else "done", error=error, stop_step=self.step_no,
                    stop_ms=_ms(time.perf_counter() - t),
                    launches=getattr(eng, "launches", 0) - prof.pop("launches0", 0))
        try:
            names = {}
            for ph in ("prefill", "mtp_prefill") if self.mtp else ("prefill",):
                regs = eng.regions((ph, 1), eng.ecfg.granularity_for(ph))
                names[ph] = [[r.name, list(getattr(r, "kinds", ()))] for r in regs]
        except Exception as e:  # noqa: BLE001 - the fake engines have no region lists
            names = dict(error=f"{type(e).__name__}: {e}"[:200])
        try:
            Path(prof["root"]).with_suffix(".json").write_text(json.dumps(dict(
                rank=self.rank, profile={k: v for k, v in prof.items()}, rec=self._prof_rec, marks=self._prof_marks,
                regions=names), default=str))
        except Exception as e:  # noqa: BLE001
            prof["error"] = prof["error"] or f"write: {type(e).__name__}: {e}"[:300]
        self._prof_rec = self._prof_marks = None
        self.log(f"prefill profile: {prof['state']} after {prof['done']} steps (stop {prof['stop_ms']} ms, "
                 f"{prof['launches']} launches{', ' + prof['error'] if prof['error'] else ''})")

    def stats(self) -> dict:
        out = super().stats()
        c = self.counters
        if self.async_export is not None:
            ax = self.async_export
            out["async_export"] = dict(max_chunks=self.exporter_async.max_chunks, exports=ax["exports"],
                                       sync_exports=ax["sync_exports"], trace=list(ax["trace"])[-64:],
                                       latency_ms={k: _pcts(list(v)) for k, v in ax["samples"].items()})
        out["step_trace"] = list(self.step_trace)[-TRACE_STATS:]
        out["rank_spread"] = list(self.rank_spread)[-TRACE_STATS:]
        out["region_trace"] = self.region_trace
        out["profile"] = None if self.prof is None else {k: v for k, v in self.prof.items() if k != "launches0"}
        out["chunk_wall_s"] = {k: round(v, 3) for k, v in self.chunk_wall.items()}
        out["pd"] = dict(role="prefill", ready_held=len(self.ready), exports_pending=len(self.exports),
                         prefilling=sum(s.in_prefill for run in self.running for s in run), prefilled=c["ready"],
                         exports=c["exports"], export_bytes=c["export_bytes"], export_steps=c["export_steps"],
                         windows=c["windows"], windows_used=c["windows_used"])
        return out
