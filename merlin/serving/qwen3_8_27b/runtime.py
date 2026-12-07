"""Per-rank driver: control-plane broadcast, warmup, and the rank-0 scheduler.

Rank 0 owns the scheduler (continuous batching over fixed slots).  Each step it
broadcasts one fixed-size int64 control message over a CPU (gloo) group; every rank
then builds the same device inputs and runs the same compiled graphs, so collective
order always matches.  Only token ids and positions go to the device; only sampled
ids and logprobs come back (rank 0 reads them).
"""

from __future__ import annotations

import collections
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import timedelta

import torch
import torch.distributed as dist

from .model import Cfg, Engine

OP_STOP, OP_DECODE, OP_PREFILL, OP_DECODE_PIPE = 0, 1, 2, 3
HDR = 8
# Pipelined decode (default): rank 0 launches decode step N+1 (input ids selected on the device
# from step N's argmax) before reading step N back, so token handling, emission, the broadcast
# and input copies overlap device work.  QWEN_DECODE_PIPELINE=0 is the previous synchronous loop.
DECODE_PIPELINE = os.environ.get("QWEN_DECODE_PIPELINE", "1") != "0"
# h20: the pipelined step's inputs (override ids, widx int64; pos int32; active, override bool) go to the
# device as one byte-packed H2D copy, viewed per dtype on the device (default); 0 = five copies.
DECODE_PACK = os.environ.get("QWEN_DECODE_PACK", "1") != "0"
# h21: device-resident decode inputs.  Every pipelined step's embed graph also returns the next step's
# pos/widx for an unchanged slot set; when rank 0 sees the same active slots and bucket, all carried
# (no override), at host positions exactly one past the previous step's, it broadcasts "advance"
# (m[2] = 1) and every rank reuses those device tensors: no H2D input copy.  Otherwise it uploads.
DECODE_RESIDENT = os.environ.get("QWEN_DECODE_RESIDENT", "1") != "0"


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


@dataclass
class Request:
    prompt: list[int]
    max_tokens: int
    ignore_eos: bool
    want_prompt_logprobs: bool
    eos_ids: frozenset
    deliver: object  # callable(list of events) run on the asyncio loop
    slot: int = -1
    n_prefilled: int = 0
    out: list = field(default_factory=list)
    out_lp: list = field(default_factory=list)
    prompt_lp: list = field(default_factory=list)  # (given_lp, top_id, top_lp) per prompt pos >= 1
    pos: int = 0
    pending: int = 0  # decode steps launched for this request but not yet read back (0 or 1)
    cancelled: bool = False
    finished: bool = False
    t_arrive: float = field(default_factory=time.time)


class Worker:
    def __init__(self, model_path: str, cfg: Cfg):
        self.rank = dist.get_rank()
        self.tp = dist.get_world_size()
        self.cfg = cfg
        self.cpu_group = dist.new_group(backend="gloo", timeout=timedelta(days=30))
        self.dev = torch.device("neuron")
        self.msg_len = HDR + max(5 * cfg.slots, 2 * cfg.chunk)
        self.msg = torch.zeros(self.msg_len, dtype=torch.int64)
        self.engine = Engine(model_path, cfg, self.rank, self.tp, self.dev, log=log)
        self.ready = False
        self.stats = collections.Counter()
        # previous decode step's device argmax ids (every rank keeps its own head output; the
        # head's argmax is global, so all ranks hold the same values); used by OP_DECODE_PIPE
        self.prev_gid = torch.zeros(cfg.slots, dtype=torch.int32).to(self.dev)
        # h21 resident inputs: (pos, active, widx) device tensors for the next step if the slot set
        # is unchanged (None after any other op), and constant all-false override / zero ids
        self.res = None
        self.ov_false = torch.zeros(cfg.slots, dtype=torch.bool).to(self.dev)
        self.oid_zero = torch.zeros(cfg.slots, dtype=torch.int64).to(self.dev)

    # ------------------------------------------------------------------ control plane
    def _bcast(self):
        dist.broadcast(self.msg, src=0, group=self.cpu_group)

    def _run_msg(self):
        """Execute the op in self.msg (all ranks).  Returns device outputs (rank 0 reads)."""
        m = self.msg
        op = int(m[0])
        c = self.cfg
        res, self.res = self.res, None
        if op == OP_DECODE_PIPE and int(m[2]):
            # h21 advance: inputs are the previous step's device-computed next pos/widx (no H2D)
            assert res is not None, "decode advance without resident inputs"
            pos, active, widx = res
            out = self.engine.decode_pipe(
                self.ov_false, self.oid_zero, self.prev_gid, pos, active, widx,
                c.buckets[int(m[1])], advance_out=True,
            )
            self.stats["pipe_advance"] += 1
            self.prev_gid, self.res = out[0], out[2]
            return out[:2]
        if op == OP_DECODE:
            B = c.slots
            bucket = c.buckets[int(m[1])]
            p = m[HDR:]
            ids = p[0:B].to(torch.int64)
            pos = p[B : 2 * B].to(torch.int32)
            active = p[2 * B : 3 * B] != 0
            widx = p[3 * B : 4 * B].clone()
            d = self.dev
            return self.engine.decode(ids.to(d), pos.to(d), active.to(d), widx.to(d), bucket)
        if op == OP_DECODE_PIPE:
            B = c.slots
            bucket = c.buckets[int(m[1])]
            p = m[HDR:]
            if DECODE_PACK:
                # one H2D copy: the five inputs, in the dtypes the graphs take, packed into one byte
                # buffer on the host; the device tensors are dtype views of its slices (no kernels)
                hb = torch.empty(22 * B, dtype=torch.uint8)
                hb[0 : 8 * B].view(torch.int64).copy_(p[0:B])  # override ids
                hb[8 * B : 16 * B].view(torch.int64).copy_(p[3 * B : 4 * B])  # widx
                hb[16 * B : 20 * B].view(torch.int32).copy_(p[B : 2 * B])  # pos
                hb[20 * B : 21 * B].view(torch.bool).copy_(p[2 * B : 3 * B] != 0)  # active
                hb[21 * B : 22 * B].view(torch.bool).copy_(p[4 * B : 5 * B] != 0)  # override
                db = hb.to(self.dev)
                self.stats["pipe_upload"] += 1
                out = self.engine.decode_pipe(
                    db[21 * B : 22 * B].view(torch.bool), db[0 : 8 * B].view(torch.int64), self.prev_gid,
                    db[16 * B : 20 * B].view(torch.int32), db[20 * B : 21 * B].view(torch.bool),
                    db[8 * B : 16 * B].view(torch.int64), bucket, advance_out=DECODE_RESIDENT,
                )
                self.prev_gid = out[0]
                if DECODE_RESIDENT:
                    self.res = out[2]
                return out[:2]
            oid = p[0:B].clone()
            pos = p[B : 2 * B].to(torch.int32)
            active = p[2 * B : 3 * B] != 0
            widx = p[3 * B : 4 * B].clone()
            ov = p[4 * B : 5 * B] != 0
            d = self.dev
            self.stats["pipe_upload"] += 1
            # all ops go to the one device queue in issue order, so this step reads the previous
            # step's prev_gid (and state/KV) after that step's graphs, without a host sync
            out = self.engine.decode_pipe(
                ov.to(d), oid.to(d), self.prev_gid, pos.to(d), active.to(d), widx.to(d), bucket,
                advance_out=DECODE_RESIDENT,
            )
            self.prev_gid = out[0]
            if DECODE_RESIDENT:
                self.res = out[2]
            return out[:2]
        if op == OP_PREFILL:
            C = c.chunk
            slot, p0, n, run_head = int(m[2]), int(m[3]), int(m[4]), int(m[5])
            p = m[HDR:]
            ids = p[0:C].clone()
            targets = p[C : 2 * C].clone()
            ar = torch.arange(C, dtype=torch.int64)
            pos = (p0 + ar).clamp(max=c.ctx - 1).to(torch.int32)
            valid = ar < n
            widx = torch.where(valid, slot * c.ctx + p0 + ar, torch.full_like(ar, self.engine.trash_row))
            last3 = n + torch.arange(3, dtype=torch.int64)
            keep = torch.tensor([1.0 if p0 > 0 else 0.0], dtype=torch.float32)
            slot_t = torch.tensor([slot], dtype=torch.int64)
            kv_len = next(b for b in c.prefill_buckets if p0 + C <= b or b >= c.ctx)
            d = self.dev
            return self.engine.prefill(
                ids.to(d), pos.to(d), valid.to(d), widx.to(d), slot_t.to(d), keep.to(d), last3.to(d),
                targets.to(d), kv_len, run_head=bool(run_head), slot_i=slot,
            )
        raise ValueError(op)

    def follower_loop(self):
        while True:
            self._bcast()
            if int(self.msg[0]) == OP_STOP:
                return
            self._run_msg()

    # ------------------------------------------------------------------ messages (rank 0)
    def _decode_msg(self, ids, pos, active, bucket_idx):
        c = self.cfg
        B = c.slots
        m = self.msg
        m.zero_()
        m[0] = OP_DECODE
        m[1] = bucket_idx
        p = m[HDR:]
        p[0:B] = torch.tensor(ids)
        p[B : 2 * B] = torch.tensor(pos)
        p[2 * B : 3 * B] = torch.tensor(active)
        widx = [s * c.ctx + pos[s] if active[s] else self.engine.trash_row for s in range(B)]
        p[3 * B : 4 * B] = torch.tensor(widx)

    def _decode_pipe_msg(self, override, oids, pos, active, bucket_idx, advance=False):
        c = self.cfg
        B = c.slots
        m = self.msg
        m.zero_()
        m[0] = OP_DECODE_PIPE
        m[1] = bucket_idx
        if advance:  # h21: no payload; every rank advances its resident inputs on the device
            m[2] = 1
            return
        p = m[HDR:]
        p[0:B] = torch.tensor(oids)
        p[B : 2 * B] = torch.tensor(pos)
        p[2 * B : 3 * B] = torch.tensor(active)
        widx = [s * c.ctx + pos[s] if active[s] else self.engine.trash_row for s in range(B)]
        p[3 * B : 4 * B] = torch.tensor(widx)
        p[4 * B : 5 * B] = torch.tensor(override)

    def _prefill_msg(self, slot, p0, chunk_ids, targets, run_head):
        c = self.cfg
        m = self.msg
        m.zero_()
        m[0] = OP_PREFILL
        m[2], m[3], m[4], m[5] = slot, p0, len(chunk_ids), int(run_head)
        p = m[HDR:]
        p[0 : len(chunk_ids)] = torch.tensor(chunk_ids)
        if targets:
            p[c.chunk : c.chunk + len(targets)] = torch.tensor(targets)

    # ------------------------------------------------------------------ warmup (all ranks)
    def warmup(self):
        """Compile and run every graph/bucket once, then again to prove no recompiles."""
        from torch_neuronx.neuron_dynamo_backend import get_dynamo_metrics, reset_dynamo_metrics

        c = self.cfg
        B = c.slots
        for rep in range(2):
            reset_dynamo_metrics()
            t0 = time.time()
            for bi, b in enumerate(c.buckets):
                self._decode_msg([0] * B, [0] * B, [0] * B, bi)
                out = self._run_msg()
                _ = [o.cpu() for o in out]
                if DECODE_PIPELINE:  # embed_select graph (+ the same group/head graphs)
                    self._decode_pipe_msg([1] * B, [0] * B, [0] * B, [0] * B, bi)
                    out = self._run_msg()
                    _ = [o.cpu() for o in out]
                    if DECODE_RESIDENT:  # h21 advance step (resident inputs, same graphs)
                        self._decode_pipe_msg(None, None, None, None, bi, advance=True)
                        out = self._run_msg()
                        _ = [o.cpu() for o in out]
                log(f"[rank{self.rank}] warm decode bucket {b} rep {rep}: {time.time() - t0:.1f}s")
            for kv in c.prefill_buckets:
                p0 = max(0, min(kv, c.ctx) - c.chunk)  # first chunk start that selects bucket kv
                for run_head in (False, True):
                    self._prefill_msg(0, p0, [1, 2, 3], [2, 3, 4], run_head)
                    out = self._run_msg()
                    if out is not None:
                        _ = [o.cpu() for o in out]
                    else:
                        torch_neuronx_sync()
                    log(f"[rank{self.rank}] warm prefill kv {kv} head={run_head} rep {rep}: {time.time() - t0:.1f}s")
            n = len(get_dynamo_metrics())
            log(f"[rank{self.rank}] warmup rep {rep}: {n} graph compiles/loads, {time.time() - t0:.1f}s")
            if rep == 1 and n != 0:
                log(f"[rank{self.rank}] WARNING: {n} recompiles on second warmup pass")
        reset_dynamo_metrics()  # from here on, any entry is a post-warmup (re)compile
        self.ready = True


def torch_neuronx_sync():
    import torch_neuronx

    torch_neuronx.synchronize()


class Scheduler:
    """Rank-0 continuous batching over ``cfg.slots`` fixed decode slots."""

    def __init__(self, worker: Worker):
        self.w = worker
        self.cfg = worker.cfg
        self.inbox: queue.Queue = queue.Queue()
        self.waiting: collections.deque = collections.deque()
        self.prefilling: collections.deque = collections.deque()
        self.free = list(range(self.cfg.slots))[::-1]
        self.active: dict[int, Request] = {}
        self.n_decode = 0
        self.t_decode = 0.0
        self.n_prefill = 0
        self.t_prefill = 0.0
        self.batch_hist = collections.Counter()
        self.last_report = time.time()
        # pipelined decode: the launched-but-unread step, as (gid, glp host copies, event, [(slot, req)])
        self.inflight = None
        self.t_launch = 0.0  # host time in broadcast + input copies + graph launches
        self.t_wait = 0.0  # host time blocked in .cpu() readback
        self.t_wall = 0.0  # whole decode iteration (launch, readback, token handling, emit)
        self.n_wall = 0
        # h21: (pos, active, bucket index) of the last pipelined step sent (resident-input check)
        self.last_pipe = None

    def submit(self, req: Request):
        self.inbox.put(req)

    # -------------------------------------------------------------- helpers
    def _release(self, req: Request):
        if req.slot >= 0:
            self.active.pop(req.slot, None)
            self.free.append(req.slot)
            req.slot = -1

    def _emit(self, events):
        if events:
            by = collections.defaultdict(list)
            for req, ev in events:
                by[req.deliver].append((req, ev))
            for deliver, evs in by.items():
                deliver(evs)

    def _push_token(self, req: Request, tok: int, lp: float, events):
        """Record one generated token; decide finish.  Returns True if the request finished."""
        if not req.ignore_eos and tok in req.eos_ids:
            req.finished = True
            events.append((req, ("finish", "stop")))
            return True
        req.out.append(tok)
        req.out_lp.append(lp)
        events.append((req, ("token", tok, lp)))
        if len(req.out) >= req.max_tokens:
            req.finished = True
            events.append((req, ("finish", "length")))
            return True
        return False

    # -------------------------------------------------------------- loop
    def run(self):
        while True:
            busy = bool(self.waiting or self.prefilling or self.active or self.inflight)
            try:
                while True:
                    req = self.inbox.get(block=not busy, timeout=None if not busy else 0)
                    if req is None:
                        self._drain()
                        self.w.msg.zero_()
                        self.w.msg[0] = OP_STOP
                        self.w._bcast()
                        return
                    self.waiting.append(req)
                    busy = True
            except queue.Empty:
                pass
            # drop cancelled requests
            for s, r in list(self.active.items()):
                if r.cancelled:
                    self._release(r)
            self.waiting = collections.deque(r for r in self.waiting if not r.cancelled)
            while self.waiting and self.free:
                req = self.waiting.popleft()
                req.slot = self.free.pop()
                self.prefilling.append(req)
            if self.prefilling:
                self._drain()  # read back the in-flight decode step before any prefill
                self._prefill_step()
            elif self.active:
                if DECODE_PIPELINE:
                    self._decode_step_pipe()
                else:
                    self._decode_step()
            elif self.inflight is not None:
                self._drain()
            self._report()

    def _prefill_step(self):
        req = self.prefilling[0]
        c = self.cfg
        if req.cancelled:
            self.prefilling.popleft()
            self._release(req)
            return
        p0 = req.n_prefilled
        chunk = req.prompt[p0 : p0 + c.chunk]
        last = p0 + len(chunk) >= len(req.prompt)
        run_head = last or req.want_prompt_logprobs
        targets = req.prompt[p0 + 1 : p0 + 1 + c.chunk]
        t0 = time.perf_counter()
        self.w._prefill_msg(req.slot, p0, chunk, targets, run_head)
        self.w._bcast()
        out = self.w._run_msg()
        events = []
        if run_head:
            gid, glp, tlp = (o.cpu() for o in out)
            if req.want_prompt_logprobs:
                for t in range(len(targets)):
                    req.prompt_lp.append((float(tlp[t]), int(gid[t]), float(glp[t])))
        self.t_prefill += time.perf_counter() - t0
        self.n_prefill += 1
        req.n_prefilled = p0 + len(chunk)
        if last:
            self.prefilling.popleft()
            n = len(chunk)
            if req.want_prompt_logprobs:
                events.append((req, ("prompt_logprobs", req.prompt_lp)))
            done = self._push_token(req, int(gid[n - 1]), float(glp[n - 1]), events)
            if done:
                self._release(req)
            else:
                req.pos = len(req.prompt)
                self.active[req.slot] = req
        self._emit(events)

    def _decode_step(self):
        c = self.cfg
        B = c.slots
        ids = [0] * B
        pos = [0] * B
        act = [0] * B
        maxpos = 0
        for s, r in self.active.items():
            ids[s] = r.out[-1]
            pos[s] = r.pos
            act[s] = 1
            maxpos = max(maxpos, r.pos)
        bi = next(i for i, b in enumerate(c.buckets) if maxpos < b)
        t0 = time.perf_counter()
        self.w._decode_msg(ids, pos, act, bi)
        self.w._bcast()
        out = self.w._run_msg()
        t1 = time.perf_counter()
        gid, glp = (o.cpu() for o in out)
        t2 = time.perf_counter()
        dt = t2 - t0
        self.t_decode += dt
        self.t_launch += t1 - t0
        self.t_wait += t2 - t1
        self.n_decode += 1
        self.batch_hist[len(self.active)] += 1
        gid = gid.tolist()
        glp = glp.tolist()
        events = []
        for s, r in list(self.active.items()):
            r.pos += 1
            if self._push_token(r, gid[s], glp[s], events):
                self._release(r)
        self._emit(events)
        self.t_wall += time.perf_counter() - t0
        self.n_wall += 1

    # -------------------------------------------------------------- pipelined decode
    def _decode_step_pipe(self):
        """Launch step N+1, then read back and handle step N (the in-flight one).

        A request is in step N+1 unless it is already complete by max_tokens counting step N's
        token; a request that finishes at step N by EOS (or is cancelled) still runs in N+1 and
        that token is discarded when N+1 is read back.  Slots carried over from N take their
        input id from N's device argmax; every other slot gets its host-known last token."""
        c = self.cfg
        B = c.slots
        t0 = time.perf_counter()
        ids = [0] * B
        pos = [0] * B
        act = [0] * B
        ov = [0] * B
        maxpos = -1
        carried = set(s for s, _ in self.inflight[3]) if self.inflight is not None else ()
        launch = []
        for s, r in self.active.items():
            if r.finished or len(r.out) + r.pending >= r.max_tokens:
                continue
            p = r.pos + r.pending
            pos[s] = p
            act[s] = 1
            if r.pending and s in carried:
                ov[s] = 0
            else:
                assert r.pending == 0
                ov[s] = 1
                ids[s] = r.out[-1]
            maxpos = max(maxpos, p)
            launch.append((s, r))
        nxt = None
        if launch:
            bi = next(i for i, b in enumerate(c.buckets) if maxpos < b)
            lp = self.last_pipe
            # h21: advance on the device only if every launched slot is carried (no override), the
            # active set and bucket are unchanged, and each host position is exactly one past the
            # previous step's (rank 0's host bookkeeping stays the source of truth)
            adv = (
                DECODE_RESIDENT and self.w.res is not None and lp is not None and not any(ov)
                and lp[1] == act and lp[2] == bi and all(pos[s] == lp[0][s] + 1 for s, _ in launch)
            )
            self.last_pipe = (pos, act, bi)
            self.w._decode_pipe_msg(ov, ids, pos, act, bi, advance=adv)
            self.w._bcast()
            out = self.w._run_msg()
            # A plain .cpu() waits for the whole device queue (it would wait for step N+1 too);
            # a non-blocking D2H copy plus an event recorded right after it completes with this
            # step, so _drain can read step N while step N+1 runs (evidence/h10/timings.md).
            hgid = out[0].to("cpu", non_blocking=True)
            hglp = out[1].to("cpu", non_blocking=True)
            ev = torch.neuron.Event()
            ev.record()
            for _, r in launch:
                r.pending += 1
            nxt = (hgid, hglp, ev, launch)
        t1 = time.perf_counter()
        self.t_launch += t1 - t0
        self._drain()
        self.inflight = nxt
        if nxt is not None:
            self.n_decode += 1
            self.batch_hist[len(launch)] += 1
        self.t_decode += time.perf_counter() - t0
        self.t_wall += time.perf_counter() - t0
        self.n_wall += 1

    def _drain(self):
        """Read back the in-flight decode step (if any) and record/emit its tokens."""
        if self.inflight is None:
            return
        hgid, hglp, ev, launched = self.inflight
        self.inflight = None
        t0 = time.perf_counter()
        ev.synchronize()  # the copies are complete only after the event (never read before it)
        gid = hgid.tolist()
        glp = hglp.tolist()
        self.t_wait += time.perf_counter() - t0
        events = []
        for s, r in launched:
            r.pending -= 1
            if r.finished or r.cancelled or r.slot != s:
                continue  # finished at the previous step (or cancelled): lookahead token discarded
            r.pos += 1
            if self._push_token(r, gid[s], glp[s], events):
                self._release(r)
        self._emit(events)

    def _report(self):
        now = time.time()
        if now - self.last_report < 10 or (self.n_decode == 0 and self.n_prefill == 0):
            return
        self.last_report = now
        dms = 1e3 * self.t_decode / max(1, self.n_decode)
        nw = max(1, self.n_wall)
        lms, wms, tms = 1e3 * self.t_launch / nw, 1e3 * self.t_wait / nw, 1e3 * self.t_wall / nw
        pms = 1e3 * self.t_prefill / max(1, self.n_prefill)
        hist = dict(sorted(self.batch_hist.items()))
        from torch_neuronx.neuron_dynamo_backend import get_dynamo_metrics

        recompiles = len(get_dynamo_metrics())  # reset at the end of warmup
        st, eng = self.w.stats, self.w.engine
        nd = st["pipe_upload"] + st["pipe_advance"]
        res = (
            f"decode inputs: {st['pipe_upload']} uploads (H2D) {st['pipe_advance']} device advances; "
            f"executions/step {eng.n_exec / max(1, nd):.1f} (gpg={eng.gpg}); "
        )
        st["pipe_upload"] = st["pipe_advance"] = 0
        eng.n_exec = 0
        log(
            f"[sched] decode steps {self.n_decode} avg {dms:.1f} ms (wall {tms:.2f} ms/iter: launch {lms:.2f} "
            f"readback wait {wms:.2f}; pipeline={int(DECODE_PIPELINE)}) (active slots/step hist {hist}); "
            f"{res}prefill chunks {self.n_prefill} avg {pms:.1f} ms; active {len(self.active)} "
            f"prefilling {len(self.prefilling)} waiting {len(self.waiting)}; graph compiles since warmup {recompiles}"
        )
        self.n_decode = self.n_prefill = self.n_wall = 0
        self.t_decode = self.t_prefill = self.t_launch = self.t_wait = self.t_wall = 0.0
        self.batch_hist.clear()
