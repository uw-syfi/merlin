"""Device A/B of P/D async host restores on one P/D prefill pool, a --gpus 16 command job: plan 62's in-loop
RestoreStager and plan 87's host-plane worker against synchronous fills. The pool is the served one (AGENTX_PD16's
PD_PREFILL_4C_MTP: 16 ranks, 4 chips, the async hand-off's exports, no-raw host units, the coded tier with --codec 1
as Job F serves it) with its real PDPrefillScheduler, driven by a restore-heavy AgentX-like session workload.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_pd_restore_ab [--arms S,T,S,T,A]

One process group of 16 ranks (probe_2chip.common.spawn_watched: progress watchdog, deadline), every rank in a fresh
temp working directory. Each rank builds the pool's engine (EngineConfig of AGENTX_PD16's prefill pool profile, with a
--tier-gib host tier), warms it as the service does (replica.warm_rank: the pool's window shapes at every context
bucket, the copy regions, the host tier's self-test THROUGH THE RESTORE STAGER (the host-plane worker, plan 87's
default), plan 57's hand-off self-test with the async export). Then, before any timing, every rank runs plan 87's
startup self-test (host_plane.restore_self_test): a 5-chunk restore and a state through the worker (T), the fallback
(T0) and the in-loop stager (A), issued between filler region launches as the step's launch loop does, read back and
compared bit for bit with the synchronous fill (S) and the source. A mismatch or an error on any rank stops every rank
(exit non-zero) before the arms. Then the arms run in one process, one after the other, each from the same start:
  S   synchronous fills, scheduled as the async ones (PDPrefillScheduler.defer_sync_restores: a restored request
      computes from the next step, its host entries held until the step's end): the control, same windows as A / T;
  T   plan 87: FLASHNEXT_PD_ASYNC_RESTORE=1 with host_kv RESTORE_MODE "plane": the host-plane worker gathers /
      decodes each chunk and copies it to the device; the step's between pieces only launch the scatters;
  T0  plan 87's fallback, RESTORE_MODE "t0": the worker gathers / decodes, the pieces copy and launch;
  A   plan 62: RESTORE_MODE "loop": whole slices in the step's between pieces, on the launch thread;
  P   synchronous fills as served today (no deferral): wall time only (its windows differ, so do its numerics).
Before every arm: every allocator rebuilt, the host store emptied (the coded store's records too), every KV pool
block zeroed (the host tier's own scatter region), the same device-pool holder taken, a new scheduler.

Workload (the parent builds it once; every rank loads the same file): --sessions conversations of real text (the
repository's sources through the checkpoint's tokenizer, a unique header per session), turn 0 a cold prompt of
--p0-min..--p0-max tokens, then --turns - 1 turns each adding --delta-min..--delta-max tokens (j224's replay: host
restores of median 83k / mean 97k tokens, deltas median 2.5k). The requests go in turn-major round-robin order, at
most --inflight at once (closed loop: the next turn of a session only after its previous one was exported). Every
request is greedy. The router's part runs on every rank from replicated scheduler state only: a request's export
order (c0 0: the whole request, as 89 % of job C's hand-offs) follows the step it became ready in. The pool keeps
only --device-tokens per chip free for the prefix cache (the rest of the KV blocks are taken out of the allocators
before the arm), so the sessions of a chip do not fit on its device: their returns restore from the host tier.

Recorded per arm and rank (DIR/ab_<i>_<arm>_r<rank>.json): every loop iteration's wall, the scheduler's step trace
row (plan 87: restore_issue_ms, the drain after the step's launches; restore_slices; plane_wait_ms, the waits for the
worker; plane_busy_ms), the synchronous restore wall (admit_wall), restores and restored tokens, the stager's
counters (per slice: the worker's gather / decode and H2D, the launch thread's H2D and scatter launches, its waits);
per request y1, d1, its placement; the fingerprint (sha256) of every hand-off record this rank exported (pd_record
arrays: KV of the whole request, restored blocks included; the GDN / PLE state; open raw keys) and of the first-token
logits (the head's top-64 values and ids of the rank's vocab shard: the step's `top_v` / `top_i` region outputs,
held); rank 0 also the sampled region timelines (`B` = a between piece: an async export or a restore launch).
summary.json (parent):
  bitwise  every exact arm (S, T, T0, A) against the first S arm: y1 / d1 per request, record fingerprints per (rank,
           request), first-token logits per (rank, request), and the step compositions (they must match for the
           pairing);
  stall    sync restore stall = per iteration the slowest rank's synchronous fill wall (S); per (S, X) pair (adjacent
           in --arms, else the nearest S) saved = sum of rank 0's iteration walls S - X (same iterations); hidden =
           saved / stall; pooled per arm kind over its steady pairs (pairs without arm 0, whose first-arm warm-up
           inflates S: j294's S spread 4.05 s, arm 0 against arm 2), all pairs as well;
  forward  per restore iteration the fastest rank's prefill_windows wall less its restore drain (X) against the
           fastest rank's prefill_windows wall (S: the restoring chip's, the last into the step), summed: the
           forward's slowdown on restore steps; the same over quiet iterations (the noise);
  stager   per arm the sum over the DP groups' leaders (each rank's stager restores its own group's requests: rank 0's
           alone counted 8 of j294's 45);
  verdict  plan 87, frozen: KILL-BITS on any output difference or rank disagreement; GO when T hides >= 60 % of S's
           stall with its forward on restore steps <= 5 % slower; KILL when T hides < 35 % or its forward is > 10 %
           slower; NO-GO otherwise.
Exit status: 0 GO, NO-GO or KILL with complete arms; 1 KILL-BITS, a failed rank (a failed self-test included) or an
incomplete arm.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import queue
import random
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from .probe_2chip.common import (CORES_PER_CHIP, chip_layout, env_meta, fresh_tmp, job_cores, main_guard, out_dir,
                                 spawn_watched)

ROOT = Path(__file__).resolve().parents[5]
ASYNC_ENV = "FLASHNEXT_PD_ASYNC_RESTORE"
CODEC_ENV = "FLASHNEXT_HOST_CODEC"
# arm -> its restore path: sync_defer (S), the stager in host_kv RESTORE_MODE plane (T) / t0 (T0) / loop (A), sync (P)
MODES = {"S": "sync_defer", "T": "plane", "T0": "t0", "A": "loop", "P": "sync"}
ASYNC_MODES = ("plane", "t0", "loop")
LOGIT_NAMES = ("top_v", "top_i")  # the target head's local top-k (region outputs of final_mix..lm_head: no variant)
# plan 87's frozen lines (the T arm): GO when it hides >= GO_HIDE of S's stall and its forward on restore steps is at
# most GO_FWD slower; KILL when it hides < KILL_HIDE or its forward is more than KILL_FWD slower
GO_HIDE, KILL_HIDE, GO_FWD, KILL_FWD = 0.60, 0.35, 0.05, 0.10
SELFTEST_MODES = ("plane", "t0", "loop")
TRACE_KEYS = ("step", "rows", "segs", "reqs", "windows", "ctx_max", "C", "bucket", "step_ms", "sched_ms", "export_ms",
              "exports", "admitted", "ready", "restores", "restore_tokens", "restore_ms", "spill_blocks", "pw_ms",
              "build_ms", "tgt_launch_ms", "tgt_wait_ms", "mtp_launch_ms", "mtp_wait_ms", "between_ms", "ac_ms",
              "gc_ms", "restore_issue_ms", "restore_slices", "plane_wait_ms", "plane_busy_ms")
COMPOSITION = ("step", "rows", "segs", "reqs", "windows", "ctx_max", "C", "admitted", "ready", "restores",
               "restore_tokens", "exports")


# ---------------------------------------------------------------------------------------------- workload (parent)
def plan_sessions(a) -> list[dict]:
    """Per session: its turn prompt lengths (cumulative), seeded."""
    rng = random.Random(a.seed)
    out = []
    for s in range(a.sessions):
        p0 = rng.randrange(a.p0_min, a.p0_max + 1)
        lens = [p0]
        for _ in range(a.turns - 1):
            lens.append(lens[-1] + rng.randrange(a.delta_min, a.delta_max + 1))
        out.append(dict(lens=lens))
    return out


def corpus_ids(a, need: int) -> list[int]:
    """`need` token ids: the repository's text through the checkpoint's tokenizer (--tokens text) or seeded random ids
    below the vocabulary (--tokens random, CPU tests)."""
    if a.tokens == "random":
        rng = random.Random(a.seed + 1)
        return [rng.randrange(1000, 150000) for _ in range(need)]
    from merlin.serving.qwen3_8_flash_next.reference.generate import load_tokenizer

    from .bench_pd_prefill import _corpus

    return _corpus(load_tokenizer(a.model_dir), need)


def prepare(a, work: Path) -> dict:
    """work/sessions.json: per session its token ids' offset in work/tokens.json and its turn lengths; a unique header
    starts every session (no prefix shared across sessions)."""
    sess = plan_sessions(a)
    need = sum(s["lens"][-1] for s in sess)
    ids = corpus_ids(a, need)
    toks, off = [], 0
    rng = random.Random(a.seed + 2)
    for k, s in enumerate(sess):
        n = s["lens"][-1]
        head = [rng.randrange(1000, 150000) for _ in range(64)]  # session-unique first two blocks
        body = ids[off:off + n - len(head)]
        off += n - len(head)
        s["offset"] = len(toks)
        toks.extend(head + body)
        assert len(head + body) == n, (k, n)
    (work / "tokens.json").write_text(json.dumps(toks))
    order = [(s, t) for t in range(a.turns) for s in range(a.sessions)]
    meta = dict(sessions=sess, order=order, tokens=len(toks), turns=a.turns, inflight=a.inflight)
    (work / "sessions.json").write_text(json.dumps(meta))
    return meta


class Workload:
    def __init__(self, work: Path):
        meta = json.loads((Path(work) / "sessions.json").read_text())
        self.tokens = json.loads((Path(work) / "tokens.json").read_text())
        self.sessions, self.order = meta["sessions"], [tuple(x) for x in meta["order"]]
        self.max_len = max(s["lens"][-1] for s in self.sessions)

    def prompt(self, s: int, t: int) -> list[int]:
        ss = self.sessions[s]
        return self.tokens[ss["offset"]:ss["offset"] + ss["lens"][t]]


# ---------------------------------------------------------------------------------------------- fingerprints
def fingerprint(arrays, per_array: dict | None = None) -> str:
    """sha256 over a record's arrays in name order (name, dtype, shape, bytes); per_array (a dict) also receives each
    array's own digest (the tail diagnosis: which arrays differ)."""
    import torch

    h = hashlib.sha256()
    for name in sorted(arrays):
        a = arrays[name]
        if per_array is not None:
            per_array[name] = fingerprint({name: a})
        h.update(name.encode())
        if isinstance(a, torch.Tensor):
            t = a.detach().contiguous().reshape(-1)
            h.update(f"{t.dtype}{tuple(a.shape)}".encode())
            if t.numel():
                h.update(t.view(torch.uint8).numpy())
        else:
            h.update(json.dumps(a, sort_keys=True, default=str).encode())
    return h.hexdigest()[:32]


class Hasher:
    """Fingerprints records on a background thread (hashlib releases the GIL on large buffers), so the step loop
    only pays the production pack. Export arrays are fresh tensors (pd_export._pd_record), safe to hash later."""

    def __init__(self, maxsize: int = 4, per_array: bool = False):
        self.per_array = per_array
        self.q: queue.Queue = queue.Queue(maxsize=maxsize)
        self.out: dict = {}
        self.err: list = []
        self.blocked_s = 0.0  # the step loop's wait for a full queue (timing distortion: reported per arm)
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                self.q.task_done()
                return
            key, info, arrays = item
            try:
                if self.per_array:
                    info["arrays"] = {}
                info["fp"] = fingerprint(arrays, info.get("arrays"))
                info["nbytes"] = int(sum(getattr(x, "numel", lambda: 0)() * getattr(x, "element_size", lambda: 0)()
                                         for x in arrays.values()))
            except Exception as e:  # noqa: BLE001 - reported, never raised on this thread
                self.err.append(f"{key}: {type(e).__name__}: {e}")
            self.out[key] = info
            self.q.task_done()

    def submit(self, key, info: dict, arrays) -> None:
        t = time.perf_counter()
        self.q.put((key, info, arrays))
        self.blocked_s += time.perf_counter() - t

    def drain(self) -> dict:
        self.q.join()
        out, self.out = self.out, {}
        return out

    def close(self) -> None:
        self.q.put(None)
        self.th.join(timeout=60)


def install_taps(eng, hasher: Hasher, logits: dict, notes: list) -> None:
    """Wrap the engine instance's export calls (fingerprint every record this rank exports) and prefill_windows (hold
    the head's top-k outputs and fingerprint the rows of the requests whose prompt ends in the step). The served code
    paths run unchanged inside the wrappers."""
    exp, fin, pw = eng.export_request, eng.export_request_finish, eng.prefill_windows

    def tap(m, arrays):
        if arrays is not None:
            info = dict(rid=int(m["rid"]), c0=int(m["c0"]), c1=int(m["c1"]), y1=m.get("y1"),
                        drafts=list(m.get("drafts") or []))
            hasher.submit(int(m["rid"]), info, arrays)

    def export_request(r, c0=0, meta=None):
        m, arrays = exp(r, c0, meta)
        tap(m, arrays)
        return m, arrays

    def export_request_finish(b):
        m, arrays = fin(b)
        tap(m, arrays)
        return m, arrays

    hold = ()
    outs = getattr(eng, "region_outputs", None)
    if outs is not None:
        try:
            key = ("prefill", 1)
            have = outs(key)
            hold = LOGIT_NAMES if all(n in have for n in LOGIT_NAMES) else ()
            if not hold:
                notes.append(f"first-token logits: {LOGIT_NAMES} are not region outputs here; not captured")
            internal, gof = getattr(eng, "_held_internal", None), getattr(eng, "granularity_of", None)
            if hold and internal is not None and gof is not None \
                    and internal(key, gof(key, max(eng.ecfg.prefill_buckets)), hold):
                hold = ()  # holding them would compile a variant region list mid-run
                notes.append(f"first-token logits: {LOGIT_NAMES} are internal to a region here; not captured")
        except Exception as e:  # noqa: BLE001 - the capture is optional
            notes.append(f"first-token logits: region_outputs failed ({type(e).__name__}: {e}); not captured")
    W = None

    def prefill_windows(windows, **kw):
        nonlocal W
        if hold:
            kw["hold"] = tuple(kw.get("hold") or ()) + hold
        out, env = pw(windows, **kw)
        if not hold or not env or LOGIT_NAMES[0] not in env:
            return out, env
        follow = kw.get("follow") or {}
        last = {}
        for w, it in enumerate(windows[eng.own]):
            if it is not None:
                last[it[0].rid] = w
        done = [(rid, w) for rid, w in last.items() if follow.get(rid) is None]
        if done:
            import torch

            tv, ti = env[LOGIT_NAMES[0]].cpu(), env[LOGIT_NAMES[1]].cpu()
            W = len(windows[eng.own])
            if tv.dim() != 2 or tv.shape[0] != W:
                if not any("shape" in n for n in notes):
                    notes.append(f"first-token logits: top_v shape {tuple(tv.shape)}, expected [{W}, k]; not captured")
                return out, env
            for rid, w in done:
                h = hashlib.sha256()
                h.update(tv[w].contiguous().view(torch.uint8).numpy())
                h.update(ti[w].contiguous().view(torch.uint8).numpy())
                j = int(tv[w].float().argmax())
                logits[int(rid)] = dict(fp=h.hexdigest()[:32], top1=[float(tv[w][j].float()), int(ti[w][j])])
        return out, env

    eng.export_request, eng.export_request_finish, eng.prefill_windows = export_request, export_request_finish, \
        prefill_windows


# ---------------------------------------------------------------------------------------------- the router's part
class Driver:
    """One arm's closed loop, identical on every rank: decisions come from replicated scheduler state only (the
    scheduler's `ready` and `live`), never from time or rank-local state."""

    def __init__(self, sched, work: Workload, inflight: int, extent_bytes, eos: int):
        self.sched, self.work, self.K, self.extent_bytes, self.eos = sched, work, inflight, extent_bytes, eos
        self.queue = collections.deque(work.order)
        self.next_rid = 1
        self.of = {}  # rid -> (session, turn)
        self.inflight: set = set()
        self.ordered: set = set()
        self.done_turn = {s: -1 for s in range(len(work.sessions))}
        self.pending: list = []
        self.outputs: dict = {}  # rid -> y1, d1, placement

    def records(self) -> list:
        recs, self.pending = self.pending, []
        while len(self.inflight) < self.K and self.queue:
            s, t = self.queue[0]
            if self.done_turn[s] != t - 1:
                break  # FIFO: the session's previous turn is still in flight
            self.queue.popleft()
            rid = self.next_rid
            self.next_rid += 1
            self.of[rid] = (s, t)
            self.inflight.add(rid)
            recs.append(dict(op="new", rid=rid, request_id=f"ab-{rid}", prompt=self.work.prompt(s, t), max_new=1,
                             ignore_eos=True, eos=[self.eos], temperature=0.0, top_k=1, top_p=1.0, seed=None,
                             affinity=f"s{s}"))
        return recs

    def after_step(self) -> int:
        """Export orders for the requests that became ready; completions. Returns the events seen (progress)."""
        sched, n = self.sched, 0
        for rid in sorted(sched.ready):
            if rid in self.ordered:
                continue
            seq = sched.ready[rid]
            c1 = len(seq.prompt)
            self.pending.append(dict(op="export", rid=rid, c0=0, offset=0, nbytes=self.extent_bytes(c1)))
            self.ordered.add(rid)
            adm = dict(seq.adm or {})
            s, t = self.of[rid]
            self.outputs[rid] = dict(s=s, t=t, P=c1, y1=int(seq.req.next_tok),
                                     d1=[int(x) for x in (seq.req.drafts or [])], group=seq.group,
                                     host=int(adm.get("host") or 0), dev=int(adm.get("dev") or 0),
                                     ready_step=sched.step_no)
            n += 1
        for rid in sorted(self.inflight):
            if rid in self.ordered and rid not in sched.live:
                self.inflight.discard(rid)
                s, t = self.of[rid]
                self.done_turn[s] = t
                self.outputs[rid]["done_step"] = sched.step_no
                n += 1
        return n

    @property
    def finished(self) -> bool:
        return not self.queue and not self.inflight and not self.pending


def pd_wire_extent(io, c1: int) -> int:
    """The arena extent of a whole request's record (c0 0), as the router sizes it (pd_runtime: extent_nbytes)."""
    return io.wire.extent_nbytes(io.geom, 0, c1, io.tp)


def hold_blocks(eng, keep_tokens: int, block: int) -> int:
    """Take KV blocks out of every group's allocator (every rank the same: replicated), leaving keep_tokens per group
    for the scheduler. Returns the local blocks held per shard."""
    out = 0
    for g in range(eng.n_groups):
        al = eng.alloc(g)
        S = al.shards
        keep = -(-keep_tokens // (block * S))
        for f in al._free:
            n = max(0, len(f) - keep)
            for _ in range(n):
                f.pop()
            out = n
    return out


def reset_engine(eng, cap_units: int, log=print) -> dict:
    """The device engine back to its post-warm-up state: allocators rebuilt (no request, no cached block or slot:
    the previous arm's scheduler and its prefix tries are dropped with them), the host store empty at its start cap
    (the coded store's records freed, its decode-ahead list emptied), no restore stager (its host-plane worker
    stopped), every KV pool block zeroed through the host tier's scatter region (k, v, compressed keys: what a restore
    writes; the raw ring rows a no-raw restore leaves are only read after the request rewrote them)."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc

    st = eng.state
    held = sum(len(al.requests) for al in st.allocs)  # the previous arm's prefix-cache entries
    st.allocs = [Alloc(st.ecfg, st.cfg, g) for g in range(len(st.allocs))]
    old = getattr(eng, "_stager", None)
    if old is not None and hasattr(old, "close"):
        old.close()
    eng._stager = None
    h = eng.host
    h.free = list(range(h.reserve_units - 1, -1, -1))
    h.cap_units = cap_units
    h.blocks.clear()
    h.states.clear()
    h._hold.clear()
    codec = getattr(h, "codec", None)
    if codec is not None:  # plan 71's coded store: every record of the previous arm, and its decode-ahead targets
        codec.prefetch([])
        h._pf_sig = None
        codec.free("b", list(codec.recs["b"]))
        codec.free("s", list(codec.recs["s"]))
    for k, v in h.stats.items():
        h.stats[k] = 0.0 if isinstance(v, float) else 0
    t0 = time.perf_counter()
    C, nb = h.chunk, eng.ecfg.num_blocks
    zeros = h._h2d(torch.zeros((C, h.unit_elems), dtype=torch.bfloat16))  # the fill's source shape: no new region
    n = 0
    for i in range(0, nb, C):
        idx = list(range(i, min(i + C, nb)))
        idx += [0] * (C - len(idx))
        h._sync(h._scatter(h.kv_pools, h._i64(idx), zeros))
        n += 1
    return dict(requests_dropped=held, zero_launches=n, zero_s=round(time.perf_counter() - t0, 3))


# ---------------------------------------------------------------------------------------------- one arm
def run_arm(eng, ecfg, profile, work: Workload, arm: str, *, rank: int, a, barrier=None, gather=None, io=None,
            aexp=None, hasher: Hasher | None = None, logits: dict | None = None, log=print, block: int = 32,
            extent_bytes=None, eos: int = 248044, gc_every: int = 0, beat=None) -> dict:
    """One arm on an engine in its start state (reset, holder taken). Returns this rank's record of it."""
    from merlin.serving.qwen3_8_flash_next.service.pd_prefill_sched import PDPrefillScheduler

    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H

    mode = MODES[arm]
    os.environ[ASYNC_ENV] = "1" if mode in ASYNC_MODES else "0"
    if mode in ASYNC_MODES:
        H.set_restore_mode(mode)  # the stager Engine.host_stager makes for this arm
    for attr in ("_stager", "stager"):  # Engine's / the CPU fakes' cached stager: each arm builds its own
        old = getattr(eng, attr, None)
        if old is not None:
            if hasattr(old, "close"):
                old.close()
            setattr(eng, attr, None)
    sched = PDPrefillScheduler(eng, ecfg, profile=profile, max_num_seqs=profile.max_num_seqs,
                               max_batch_tokens=profile.max_batch_tokens, block=block, emit=None, trace=False,
                               exporter=io.export_to_arena if io is not None else None, sync=barrier,
                               exporter_async=aexp, gather=gather, profiler=None, rank=rank, log=log)
    if mode == "sync_defer":
        sched.defer_sync_restores()
    smode = getattr(sched.stager, "mode", "loop") if sched.stager is not None else None
    if (mode in ASYNC_MODES) != (sched.stager is not None) or (mode == "sync_defer") != sched.defer_restores \
            or (mode in ASYNC_MODES and smode != mode):
        raise RuntimeError(f"arm {arm}: stager {smode}, defer {sched.defer_restores} for {mode}")
    sched.region_every = a.region_every if rank == 0 else 0
    sgc = None
    if gc_every:
        from merlin.serving.qwen3_8_flash_next.service.pd_rank import SyncGc

        sgc = SyncGc(gc_every)
    drv = Driver(sched, work, a.inflight, extent_bytes or (lambda c1: 0), eos)
    rows, regions = [], []
    idle, it = 0, 0
    st0 = dict(sched.stager.stats) if sched.stager is not None else None
    t_arm = time.perf_counter()
    while not drv.finished:
        t0 = time.perf_counter()
        recs = drv.records()
        aw = sched.admit_wall["host_restore"]
        hc = sched._host_counts()
        ss = dict(sched.stager.stats) if sched.stager is not None else None
        n_trace = len(sched.step_trace)
        last = sched.step_trace[-1] if n_trace else None
        t1 = time.perf_counter()
        info = sched.step(recs)
        t2 = time.perf_counter()
        ev = drv.after_step()
        if sgc is not None:
            sgc.after_step(sched.counters["steps"])
        hc1 = sched._host_counts()
        t3 = time.perf_counter()
        row = dict(i=it, step_no=sched.step_no, carrying=info is not None, wall_ms=round(1e3 * (t3 - t0), 3),
                   sched_step_ms=round(1e3 * (t2 - t1), 3), drv_ms=round(1e3 * (t1 - t0 + t3 - t2), 3),
                   restore_ms=round(1e3 * (sched.admit_wall["host_restore"] - aw), 3), restores=hc1[2] - hc[2],
                   restore_tokens=hc1[3] - hc[3], spill_blocks=hc1[0] - hc[0], new=sum(r["op"] == "new" for r in recs),
                   orders=sum(r["op"] == "export" for r in recs))
        if sched.step_trace and sched.step_trace[-1] is not last:
            tr = sched.step_trace[-1]
            row["trace"] = {k: tr.get(k) for k in TRACE_KEYS}
        if ss is not None:
            row["stager"] = {k: sched.stager.stats[k] - ss[k] for k in ss}
        if rank == 0 and sched.region_trace is not None and sched.region_trace.get("step") == sched.step_no \
                and info is not None:
            regions.append(sched.region_trace)
        rows.append(row)
        it += 1
        progress = info is not None or ev or recs
        idle = 0 if progress else idle + 1
        if idle > a.idle_iters:
            free = [eng.alloc(g).free_counts() for g in range(eng.n_groups)]
            raise RuntimeError(f"arm {arm}: no progress for {idle} iterations: queue {len(drv.queue)}, in flight "
                               f"{sorted(drv.inflight)[:8]}, ready {sorted(sched.ready)[:8]}, waiting "
                               f"{[s.rid for s in sched.waiting][:8]}, free {free}")
        if beat is not None and it % 20 == 0:
            beat(f"arm {arm} iteration {it}: {len(drv.outputs)} ready, {len(drv.queue)} queued")
    wall_s = time.perf_counter() - t_arm
    out = dict(arm=arm, mode=mode, rank=rank, own=getattr(eng, "own", None), tp_rank=getattr(eng, "tp_rank", None),
               stager_mode=smode, iterations=it, wall_s=round(wall_s, 3), rows=rows,
               outputs={str(k): v for k, v in drv.outputs.items()}, regions=regions,
               counters=dict(sched.counters), admit_wall=dict(sched.admit_wall), wall=dict(sched.wall),
               host=sched.host_stats() if hasattr(sched, "host_stats") else None)
    if sched.stager is not None:
        out["stager"] = {k: sched.stager.stats[k] - st0.get(k, 0) for k in sched.stager.stats}
    if sched.async_export is not None:
        out["async_export"] = dict(exports=sched.async_export["exports"],
                                   sync_exports=sched.async_export["sync_exports"])
    if hasher is not None:
        t = time.perf_counter()
        out["exports"] = {str(k): v for k, v in hasher.drain().items()}
        out["hash_wait_s"] = round(time.perf_counter() - t, 3)
        out["hash_errors"] = list(hasher.err)
        out["hash_blocked_s"] = round(hasher.blocked_s, 3)
        hasher.err.clear()
        hasher.blocked_s = 0.0
    if logits is not None:
        out["logits"] = {str(k): v for k, v in logits.items()}
        logits.clear()
    return out


# ---------------------------------------------------------------------------------------------- the device rank
def ab_rank(rank: int, world: int, a) -> None:
    os.chdir(fresh_tmp(f"ab_r{rank}_"))
    from .bench_pd_prefill import Progress

    prog_ = Progress(Path(a.hb_dir), rank)
    import gc

    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier
    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import BLOCK
    from merlin.serving.qwen3_8_flash_next.service import pd_rank as PR
    from merlin.serving.qwen3_8_flash_next.service.replica import warm_rank

    out = Path(a.out)
    verbose = rank == 0

    def log(*args):
        if verbose or any("FAIL" in str(x) or "MISMATCH" in str(x) for x in args):
            print(f"[r{rank}]", *args, flush=True)

    if a.cores[rank] // CORES_PER_CHIP != a.cores[4 * (rank // 4)] // CORES_PER_CHIP:
        raise SystemExit(f"rank {rank}: core {a.cores[rank]} is not on its TP group's chip")
    profile = pool_profile(a)
    kw = profile.engine_kwargs()
    if getattr(a, "attn", ""):  # plan 62: the prefill attention back (e.g. "auto": the masked scan, deterministic)
        kw = dict(kw, impls=dict(kw["impls"], qsa_prefill_attn=a.attn))
    ecfg = EngineConfig(**dict(kw, model_dir=a.model_dir))
    prog_("construct")
    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H

    os.environ[ASYNC_ENV] = "1"  # warm_host's self-test sends its second fills through a RestoreStager
    H.set_restore_mode("plane")  # ... the host-plane worker's (plan 87's served default)
    os.environ[CODEC_ENV] = "1" if a.codec else "0"  # Job F's coded tier (plan 71), its restore decode included
    eng = Engine(ecfg, rank, world, log=log)
    eng.progress = prog_.region
    spec = SimpleNamespace(phases=[0], index=0, beats=_Beats(prog_), profile_obj=profile, profile=None)
    io = PR.ArenaIO(eng, SimpleNamespace(arenas=None), log=log)
    aexp = PR.AsyncExport(io)
    prog_("warm-up")
    shapes = PR.role_shapes(profile, "prefill", BLOCK)
    ready = warm_rank(eng, ecfg, spec, block=BLOCK, barrier=barrier, log=log, shapes=shapes, copy_regions=True,
                      before_barrier=lambda: dict(pd_selftest=PR.selftest_export(eng, io, log, aexp)))
    os.environ[ASYNC_ENV] = "0"
    eng.progress = prog_.region
    cap0 = eng.host.cap_units
    prog_("restore self-test")
    st_out = restore_selftest(eng, rank, world, cap0, log)  # every rank, bitwise, before any timing; raises
    work = Workload(Path(a.work))
    cap = pd_wire_extent(io, work.max_len)
    scratch = bytearray(cap)
    io.arena = SimpleNamespace(view=memoryview(scratch), nbytes=cap)  # the arena pack's cost, into one extent
    hasher, logits, notes = Hasher(), {}, []
    install_taps(eng, hasher, logits, notes)
    head = dict(rank=rank, core=a.cores[rank], chip=a.cores[rank] // CORES_PER_CHIP, own=eng.own, tp_rank=eng.tp_rank,
                kv_shard=eng.kv_shard, host_layout=eng.host_layout(), kv_layout=eng.kv_layout(),
                warmup_s=ready.get("warmup_s"), shapes=ready.get("shapes"), host_mem=ready.get("host_mem"),
                pd_selftest=ready.get("pd_selftest"), extent_bytes=cap, notes=notes,
                region_outputs_hold=bool(not notes), restore_selftest=st_out, codec=bool(a.codec),
                host_ready=ready.get("host"))
    (out / f"ab_head_r{rank}.json").write_text(json.dumps(head, default=str))
    log(f"ready: warm-up {ready.get('warmup_s')} s, host layout {eng.host_layout()}, extent {cap} B, notes {notes}")
    gc.collect()
    gc.freeze()
    every = PR.gc_sync_every("prefill")
    t_start = time.time()
    for i, arm in enumerate(a.arms):
        go = [time.time() - a.t0 < a.arm_budget_s] if rank == 0 else [None]
        dist.broadcast_object_list(go, src=0)  # one decision for every rank
        if not go[0]:
            log(f"arm {i} {arm}: skipped (time budget)")
            break
        prog_(f"arm {i} {arm}: reset")
        rs = reset_engine(eng, cap0, log)
        held = hold_blocks(eng, a.device_tokens, BLOCK)
        barrier()
        prog_(f"arm {i} {arm}: run")
        t0 = time.time()
        try:
            res = run_arm(eng, ecfg, profile, work, arm, rank=rank, a=a, barrier=barrier, gather=PR.gather_rows,
                          io=io, aexp=aexp, hasher=hasher, logits=logits, log=log, block=BLOCK,
                          extent_bytes=lambda c1: pd_wire_extent(io, c1),
                          eos=eng.cfg.eos_token_id, gc_every=every, beat=prog_ if rank == 0 else None)
        except Exception as e:
            err = dict(arm=arm, rank=rank, error=f"{type(e).__name__}: {e}")
            (out / f"ab_{i}_{arm}_r{rank}.json").write_text(json.dumps(err, default=str))
            raise
        res.update(index=i, reset=rs, held_local_blocks=held, t_start=t0, t_end=time.time())
        (out / f"ab_{i}_{arm}_r{rank}.json").write_text(json.dumps(res, default=str))
        log(f"arm {i} {arm}: {res['iterations']} iterations in {res['wall_s']} s, restores "
            f"{res['counters'].get('host_hits')}, stager {res.get('stager')}, hash wait {res.get('hash_wait_s')} s")
        del res
        gc.collect()  # the arm's scheduler, tries and requests: outside the next arm's timing
        barrier()
    hasher.close()
    log(f"arms done in {time.time() - t_start:.0f} s")


def restore_selftest(eng, rank: int, world: int, cap0: int, log=print) -> dict:
    """Plan 87's startup self-test on this rank (host_plane.restore_self_test: T, T0 and A against S, bit for bit, at
    the regions' shapes, between filler region launches), from a reset engine; every rank's result goes round
    (all_gather_object), and any failure stops every rank here, before the arms (RuntimeError naming the ranks)."""
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H
    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_plane as HP

    reset_engine(eng, cap0, log)
    h = eng.host
    C = h.chunk
    K = (H.RESTORE_BUFS + 2) * C
    need = (len(SELFTEST_MODES) + 1) * K + C
    t = time.perf_counter()
    out, err = None, None
    try:
        out = HP.restore_self_test(h, eng.prefill_wait_lag, list(range(1, need + 1)), [1, 2, 3, 4],
                                   modes=SELFTEST_MODES, log=log)
    except Exception as e:  # noqa: BLE001 - every rank learns of it below, then this one raises
        err = f"{type(e).__name__}: {e}"[:2000]
    res = [None] * world
    dist.all_gather_object(res, dict(rank=rank, ok=err is None, err=err))
    bad = [r for r in res if not r["ok"]]
    if bad:
        log(f"restore self-test FAILED on ranks {[r['rank'] for r in bad]}: {bad[0]['err']}")
        raise RuntimeError(f"plan 87 restore self-test failed on ranks {[r['rank'] for r in bad]}: {bad[0]['err']}")
    out["wall_s"] = round(time.perf_counter() - t, 3)
    log(f"restore self-test passed on all {world} ranks (rank {rank}: {out})")
    return out


class _Beats:
    """replica.beat's slot array for warm_rank: every warm-up region call beats this rank's watchdog file (rate
    limited), as the supervisor's beats array does for the service."""

    def __init__(self, prog):
        self.prog, self.last = prog, 0.0

    def __setitem__(self, index, t):
        if t - self.last > 20:
            self.last = t
            self.prog.beat.path.write_text(f"{t:.0f} {self.prog.phase} / warm-up\n")


def pool_profile(a):
    """AGENTX_PD16's prefill pool profile with the A/B's host tier (bytes and reservation --tier-gib, no-raw units as
    served)."""
    from dataclasses import replace

    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    p = PROFILES["AGENTX_PD16"].pool_profile("prefill")
    gib = int(a.tier_gib * 2 ** 30)
    return replace(p, host_kv_bytes=gib, host_kv_reserve_bytes=gib)


# ---------------------------------------------------------------------------------------------- summary (parent)
def _load(out: Path, i: int, arm: str, world: int) -> list | None:
    rows = []
    for r in range(world):
        f = out / f"ab_{i}_{arm}_r{r}.json"
        if not f.is_file():
            return None
        rows.append(json.loads(f.read_text()))
    return rows


def compare(ref: list, got: list) -> dict:
    """Output differences of arm `got` against arm `ref` (per rank files)."""
    d = dict(y1=0, d1=0, exports=0, exports_missing=0, logits=0, logits_missing=0, requests=0, first=[])
    o0, o1 = ref[0]["outputs"], got[0]["outputs"]
    d["requests"] = len(o0)
    for rid, x in o0.items():
        y = o1.get(rid)
        if y is None or y["y1"] != x["y1"]:
            d["y1"] += 1
            if len(d["first"]) < 8:
                d["first"].append(dict(rid=rid, what="y1", ref=x.get("y1"), got=None if y is None else y["y1"]))
        if y is not None and y["d1"] != x["d1"]:
            d["d1"] += 1
    for r0, r1 in zip(ref, got):
        for key, kd, km in (("exports", "exports", "exports_missing"), ("logits", "logits", "logits_missing")):
            a0, a1 = r0.get(key) or {}, r1.get(key) or {}
            for rid, x in a0.items():
                y = a1.get(rid)
                if y is None:
                    d[km] += 1
                elif y.get("fp") != x.get("fp"):
                    d[kd] += 1
                    if len(d["first"]) < 8:
                        d["first"].append(dict(rid=rid, rank=r0["rank"], what=key, ref=x, got=y))
            d[km] += sum(1 for rid in a1 if rid not in a0)
    d["exports_checked"] = sum(len(r.get("exports") or {}) for r in ref)
    d["logits_checked"] = sum(len(r.get("logits") or {}) for r in ref)
    d["equal"] = not any(d[k] for k in ("y1", "d1", "exports", "exports_missing", "logits", "logits_missing"))
    return d


def rank_agreement(arm: list) -> int:
    """Requests whose y1 / d1 differ between ranks of one arm (replicated: 0)."""
    o0 = arm[0]["outputs"]
    return sum(1 for r in arm[1:] for rid, x in r["outputs"].items()
               if o0.get(rid, {}).get("y1") != x["y1"] or o0.get(rid, {}).get("d1") != x["d1"])


def compositions(ref: list, got: list) -> dict:
    r0, r1 = ref[0]["rows"], got[0]["rows"]
    if len(r0) != len(r1):
        return dict(equal=False, why=f"iterations {len(r0)} vs {len(r1)}")
    for x, y in zip(r0, r1):
        a_ = {k: (x.get("trace") or {}).get(k) for k in COMPOSITION}
        b_ = {k: (y.get("trace") or {}).get(k) for k in COMPOSITION}
        if a_ != b_ or x["carrying"] != y["carrying"]:
            return dict(equal=False, why=f"iteration {x['i']}: {a_} vs {b_}")
    return dict(equal=True, iterations=len(r0))


def stall_pair(S: list, A: list) -> dict:
    """Restore stall of a sync (deferred) arm and an async arm over the same iterations."""
    n = len(S[0]["rows"])
    sync_ms = [max(r["rows"][i]["restore_ms"] for r in S) for i in range(n)]
    ws, wa = [x["wall_ms"] for x in S[0]["rows"]], [x["wall_ms"] for x in A[0]["rows"]]
    carrying = sum(x["carrying"] for x in S[0]["rows"])
    stall_s = sum(sync_ms)
    saved = sum(ws) - sum(wa)
    rest = [i for i in range(n) if sync_ms[i] == 0 and not any(r["rows"][i]["restores"] for r in S)]
    quiet = set(rest)
    out = dict(iterations=n, carrying=carrying, wall_sync_s=round(sum(ws) / 1e3, 3),
               wall_async_s=round(sum(wa) / 1e3, 3),
               sync_stall_s=round(stall_s / 1e3, 3), saved_s=round(saved / 1e3, 3),
               async_stall_s=round((stall_s - saved) / 1e3, 3),
               sync_stall_per_iter_ms=round(stall_s / max(n, 1), 2),
               async_stall_per_iter_ms=round((stall_s - saved) / max(n, 1), 2),
               sync_stall_per_carrying_ms=round(stall_s / max(carrying, 1), 2),
               async_stall_per_carrying_ms=round((stall_s - saved) / max(carrying, 1), 2),
               drop=round(saved / stall_s, 4) if stall_s > 0 else None,
               restore_iterations=n - len(rest),
               # iterations without a restore in S: S - A there is noise plus the async arm's leftovers
               quiet_diff_s=round(sum(ws[i] - wa[i] for i in rest) / 1e3, 3),
               restore_diff_s=round(sum(ws[i] - wa[i] for i in range(n) if i not in quiet) / 1e3, 3))
    return out


def fwd_pair(S: list, X: list) -> dict:
    """The forward on restore steps, T (X) against S on the same iterations: per iteration the FASTEST rank's
    prefill_windows wall, less (X) its restore drain after the launches (restore_issue_ms: counted in the stall, not
    the forward), summed over the iterations where S restored, and over the quiet ones (the noise). The fastest rank
    is the last one into the step: it waits for no other rank's boundary (S's non-restoring ranks wait out the
    restoring chip's fill inside their prefill_windows, so the slowest rank's would hold the stall), and a forward the
    worker slows (DMA contention, late launches on any chip) is slower on every rank. ratio - 1 = the slowdown; the
    slowest rank's ratio is kept too (pw_max_*)."""
    n = len(S[0]["rows"])

    def tr(arm, r, i, k):
        return ((arm[r]["rows"][i].get("trace") or {}).get(k)) or 0.0

    rest = [i for i in range(n) if any(r["rows"][i]["restores"] or r["rows"][i]["restore_ms"] for r in S)]
    quiet = [i for i in range(n) if i not in set(rest) and S[0]["rows"][i].get("trace")]
    out = {}
    for name, its in (("restore", rest), ("quiet", quiet)):
        s_ = sum(min(tr(S, r, i, "pw_ms") for r in range(len(S))) for i in its)
        x_ = sum(min(tr(X, r, i, "pw_ms") - tr(X, r, i, "restore_issue_ms") for r in range(len(X))) for i in its)
        sm = sum(max(tr(S, r, i, "pw_ms") for r in range(len(S))) for i in its)
        xm = sum(max(tr(X, r, i, "pw_ms") - tr(X, r, i, "restore_issue_ms") for r in range(len(X))) for i in its)
        dr = sum(max(tr(X, r, i, "restore_issue_ms") for r in range(len(X))) for i in its)
        out[name] = dict(iterations=len(its), pw_sync_s=round(s_ / 1e3, 3), fwd_async_s=round(x_ / 1e3, 3),
                         drain_max_s=round(dr / 1e3, 3), ratio=round(x_ / s_, 4) if s_ > 0 else None,
                         pw_max_sync_s=round(sm / 1e3, 3), pw_max_async_s=round(xm / 1e3, 3),
                         ratio_max=round(xm / sm, 4) if sm > 0 else None)
    r, q = out["restore"]["ratio"], out["quiet"]["ratio"]
    out["slowdown"] = None if r is None else round(r - 1, 4)
    out["slowdown_vs_quiet"] = None if r is None or q is None else round(r - q, 4)
    return out


def b_pieces(arm: list) -> dict:
    ev = [e for rt in arm[0].get("regions") or [] for e in rt.get("events") or []]
    n_steps = len(arm[0].get("regions") or [])
    b = [e for e in ev if e[0] == "B"]
    return dict(sampled_steps=n_steps, b_pieces=len(b), b_ms=round(sum(e[3] - e[2] for e in b), 2),
                per_step=round(len(b) / max(n_steps, 1), 2))


def group_stager(arm: list) -> dict:
    """The arm's stager counters summed over the DP groups' leaders (the first rank of each group): every rank's
    stager restores its own group's requests only (Engine.new_request_host), so rank 0's alone counts group 0's (the
    j294 '8 of 45' artifact); max_* are the slowest rank's (its drain, its waits for the worker)."""
    lead: dict = {}
    for r in arm:
        g = r.get("own")
        if g is None:
            g = r["rank"]
        lead.setdefault(g, r)
    tot: dict = {}
    for r in lead.values():
        for k, v in (r.get("stager") or {}).items():
            if isinstance(v, (int, float)):
                tot[k] = tot.get(k, 0) + v
    out = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in tot.items()}
    out["groups"] = {str(g): (r.get("stager") or {}).get("restores", 0) for g, r in sorted(lead.items())}
    for k in ("drain_s", "ready_wait_s", "stage_s", "h2d_worker_s", "h2d_main_s", "launch_s", "reclaim_s",
              "worker_busy_s"):
        vals = [(r.get("stager") or {}).get(k) for r in arm]
        vals = [v for v in vals if v is not None]
        if vals:
            out["max_" + k] = round(max(vals), 4)
    sl = out.get("slices") or 0
    if sl and "stage_s" in out:  # per slice, ms (the slice split: worker gather / decode and H2D, main thread)
        out["per_slice_ms"] = {k: round(1e3 * out[k] / sl, 3) for k in (
            "stage_s", "h2d_worker_s", "h2d_main_s", "launch_s", "reclaim_s") if k in out}
    return out


def pair_arms(arms: list, done: dict) -> list:
    """(S index, X index) for every X in (T, T0, A): each adjacent S, else the nearest S (X runs the same windows as
    any S: the compositions are checked)."""
    out = []
    for i, x in enumerate(arms):
        if i not in done or MODES[x] not in ASYNC_MODES:
            continue
        adj = [j for j in (i - 1, i + 1) if j in done and arms[j] == "S"]
        if not adj:
            ss = sorted((abs(j - i), j) for j in done if arms[j] == "S")
            adj = [ss[0][1]] if ss else []
        out += [(j, i) for j in adj]
    return sorted(out, key=lambda p: (p[1], p[0]))


def summarize(out: Path, a, world: int, rc: int) -> dict:
    arms = {}
    for i, arm in enumerate(a.arms):
        rows = _load(out, i, arm, world)
        if rows is None or any("error" in r for r in rows):
            arms[i] = None if rows is None else [r for r in rows if "error" in r][:2]
            continue
        arms[i] = rows
    S = dict(arms=a.arms, rc=rc, complete=[i for i, v in arms.items() if isinstance(v, list) and v and "rows" in v[0]])
    done = {i: v for i, v in arms.items() if isinstance(v, list) and v and "rows" in v[0]}
    S["errors"] = {i: v for i, v in arms.items() if not (isinstance(v, list) and v and "rows" in v[0])}
    heads = []
    for r in range(world):
        f = out / f"ab_head_r{r}.json"
        if f.is_file():
            heads.append(json.loads(f.read_text()))
    S["restore_selftest"] = dict(ranks=sum(1 for h in heads if h.get("restore_selftest")), world=world,
                                 rank0=heads[0].get("restore_selftest") if heads else None)
    per_arm = {}
    for i, v in done.items():
        r0 = v[0]
        per_arm[i] = dict(arm=a.arms[i], mode=MODES[a.arms[i]], iterations=r0["iterations"], wall_s=r0["wall_s"],
                          carrying=sum(x["carrying"] for x in r0["rows"]),
                          requests=len(r0["outputs"]),
                          host_restores=sum(1 for o in r0["outputs"].values() if o.get("host")),
                          restored_tokens=sum(o.get("host") or 0 for o in r0["outputs"].values()),
                          sync_restore_ms_max_rank=round(sum(max(r["rows"][k]["restore_ms"] for r in v)
                                                             for k in range(len(r0["rows"]))), 1),
                          stager=group_stager(v), stager_rank0=r0.get("stager") or {}, b=b_pieces(v),
                          hash_wait_s=max(r.get("hash_wait_s") or 0 for r in v),
                          hash_blocked_s=max(r.get("hash_blocked_s") or 0 for r in v),
                          hash_errors=[e for r in v for e in r.get("hash_errors") or []][:4],
                          exports=sum(len(r.get("exports") or {}) for r in v),
                          logits=sum(len(r.get("logits") or {}) for r in v),
                          reset=r0.get("reset"), held_local_blocks=r0.get("held_local_blocks"),
                          rank_disagree=rank_agreement(v))
    S["per_arm"] = per_arm
    exact = [i for i in done if MODES[a.arms[i]] == "sync_defer" or MODES[a.arms[i]] in ASYNC_MODES]
    ref = next((i for i in exact if a.arms[i] == "S"), None)
    S["bitwise"] = {}
    S["composition"] = {}
    if ref is not None:
        for i in exact:
            if i == ref:
                continue
            S["bitwise"][i] = compare(done[ref], done[i])
            S["composition"][i] = compositions(done[ref], done[i])
    pairs = []
    for s_i, x_i in pair_arms(a.arms, done):
        p = stall_pair(done[s_i], done[x_i])
        p.update(sync_arm=s_i, async_arm=x_i, kind=a.arms[x_i], steady=0 not in (s_i, x_i),
                 composition=compositions(done[s_i], done[x_i]), forward=fwd_pair(done[s_i], done[x_i]))
        pairs.append(p)
    S["pairs"] = pairs
    kinds = {}
    for x in ("T", "T0", "A"):
        px = [p for p in pairs if p["kind"] == x]
        if not px:
            continue
        steady = [p for p in px if p["steady"]] or px
        k = {}
        for name, ps in (("steady", steady), ("all", px)):
            st_, sv = sum(p["sync_stall_s"] for p in ps), sum(p["saved_s"] for p in ps)
            rs_ = sum(p["restore_diff_s"] for p in ps)
            fs, fx = sum(p["forward"]["restore"]["pw_sync_s"] for p in ps), \
                sum(p["forward"]["restore"]["fwd_async_s"] for p in ps)
            k[name] = dict(pairs=[(p["sync_arm"], p["async_arm"]) for p in ps], sync_stall_s=round(st_, 3),
                           saved_s=round(sv, 3), hidden=round(sv / st_, 4) if st_ > 0 else None,
                           hidden_restore_iters=round(rs_ / st_, 4) if st_ > 0 else None,
                           fwd_slowdown=round(fx / fs - 1, 4) if fs > 0 else None)
        kinds[x] = k
    S["kinds"] = kinds
    noise = {}
    for x in ("S", "T", "T0", "A"):
        idx = [i for i in done if a.arms[i] == x]
        if len(idx) >= 2:
            w = [sum(r["wall_ms"] for r in done[i][0]["rows"]) / 1e3 for i in idx]
            noise[x] = dict(arms=idx, wall_s=[round(v, 3) for v in w], spread_s=round(max(w) - min(w), 3))
    S["noise"] = noise
    pi = [i for i in done if a.arms[i] == "P"]
    if pi and ref is not None:
        p = done[pi[0]]
        o_ref = done[ref][0]["outputs"]
        agree = sum(1 for rid, o in p[0]["outputs"].items() if o_ref.get(rid, {}).get("y1") == o["y1"])
        S["P"] = dict(arm=pi[0], wall_s=per_arm[pi[0]]["wall_s"], y1_agree=agree, requests=len(p[0]["outputs"]),
                      async_wall_s=[per_arm[i]["wall_s"] for i in done if MODES[a.arms[i]] in ASYNC_MODES])
    bit_ok = bool(S["bitwise"]) and all(v["equal"] for v in S["bitwise"].values())
    disagree = sum(v["rank_disagree"] for v in per_arm.values())
    comp_ok = all(v.get("equal") for v in S["composition"].values())
    logits_checked = min((v["logits_checked"] for v in S["bitwise"].values()), default=0)
    exports_checked = min((v["exports_checked"] for v in S["bitwise"].values()), default=0)
    t = kinds.get("T", {}).get("steady") or {}
    hide, slow = t.get("hidden"), t.get("fwd_slowdown")
    if (S["bitwise"] and not bit_ok) or disagree:
        verdict = "KILL-BITS"
    elif not t or not comp_ok or hide is None or slow is None or not logits_checked or not exports_checked:
        verdict = "INCOMPLETE"
    elif hide < KILL_HIDE or slow > KILL_FWD:
        verdict = "KILL"
    elif hide >= GO_HIDE and slow <= GO_FWD:
        verdict = "GO"
    else:
        verdict = "NO-GO"
    S["verdict"] = dict(verdict=verdict, bitwise=bit_ok, compositions_equal=comp_ok, rank_disagree=disagree,
                        logits_checked=logits_checked, exports_checked=exports_checked, T_hidden=hide,
                        T_fwd_slowdown=slow, T0_hidden=(kinds.get("T0", {}).get("steady") or {}).get("hidden"),
                        A_hidden=(kinds.get("A", {}).get("steady") or {}).get("hidden"),
                        line=f"plan 87 (T arm, steady pairs): GO if bitwise, hidden >= {GO_HIDE} and forward "
                             f"slowdown on restore steps <= {GO_FWD}; KILL if hidden < {KILL_HIDE} or slowdown > "
                             f"{KILL_FWD}; KILL-BITS on any output difference; else NO-GO")
    return S


# ---------------------------------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arms", default="S,T,S,T,A", help=f"comma-separated, of {sorted(MODES)}")
    ap.add_argument("--sessions", type=int, default=16)
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--p0-min", type=int, default=32768)
    ap.add_argument("--p0-max", type=int, default=98304)
    ap.add_argument("--delta-min", type=int, default=1024)
    ap.add_argument("--delta-max", type=int, default=4096)
    ap.add_argument("--inflight", type=int, default=8)
    ap.add_argument("--device-tokens", type=int, default=131072,
                    help="KV tokens per chip left to the scheduler (the rest of the pool: held out of the allocators)")
    ap.add_argument("--tier-gib", type=float, default=8.0, help="host tier per rank (bytes and reservation)")
    ap.add_argument("--seed", type=int, default=62)
    ap.add_argument("--attn", default="", help="qsa_prefill_attn override (plan 62: \"auto\", the masked scan, whose "
                    "in-context runs are bitwise equal, so the S / A comparison isolates the restores; default: served)")
    ap.add_argument("--codec", type=int, choices=(0, 1), default=1,
                    help="FLASHNEXT_HOST_CODEC for the pool (1: plan 71's coded tier, as Job F serves it)")
    ap.add_argument("--tokens", choices=("text", "random"), default="text")
    ap.add_argument("--model-dir", default="/model")
    ap.add_argument("--region-every", type=int, default=4, help="rank 0's region timeline every this many steps")
    ap.add_argument("--idle-iters", type=int, default=2000, help="iterations without progress before an arm fails")
    ap.add_argument("--stall-s", type=float, default=900.0, help="watchdog: no rank progress for this long")
    ap.add_argument("--deadline-s", type=float, default=3300.0, help="the group is stopped this long after the spawn")
    ap.add_argument("--arm-budget-s", type=float, default=2900.0,
                    help="no arm starts later than this after the job start (rank 0 decides, broadcast)")
    a = ap.parse_args(argv)
    a.arms = [x for x in a.arms.split(",") if x]
    assert a.arms and all(x in MODES for x in a.arms), a.arms
    assert a.p0_min <= a.p0_max and a.delta_min <= a.delta_max and a.turns >= 2 and a.inflight >= 1
    return a


def main() -> int:
    a = parse_args()
    a.t0 = time.time()
    out = out_dir()
    a.out = str(out)
    a.hb_dir = str(out / "hb")
    a.work = fresh_tmp("ab_work_")
    cores = job_cores(16)
    lay = chip_layout(cores)
    if len(lay) != 4 or any(v != CORES_PER_CHIP for v in lay.values()):
        print(f"TOPOLOGY: cores {cores} are not 4 whole chips ({lay})", flush=True)
        return 3
    a.cores = cores
    meta = prepare(a, Path(a.work))
    lens = [s["lens"] for s in meta["sessions"]]
    plan = dict(args={k: v for k, v in vars(a).items() if k not in ("cores",)}, cores=cores, chips=lay,
                env=env_meta(), sessions=len(lens), requests=len(meta["order"]),
                prompt_tokens=sum(sum(x) for x in lens), max_len=max(x[-1] for x in lens),
                cold_tokens=sum(x[0] for x in lens))
    (out / "plan.json").write_text(json.dumps(plan, default=str))
    print("PLAN " + json.dumps({k: plan[k] for k in ("sessions", "requests", "prompt_tokens", "max_len",
                                                       "cold_tokens")}), flush=True)
    rc = spawn_watched(ab_rank, cores, a, Path(a.hb_dir), a.stall_s, "ab", deadline_s=a.deadline_s)
    print(f"AB rc={rc} after {time.time() - a.t0:.0f} s", flush=True)
    S = summarize(out, a, len(cores), rc)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=str))
    print("SUMMARY " + json.dumps(dict(verdict=S["verdict"], kinds=S["kinds"], pairs=[{k: p.get(k) for k in (
        "sync_arm", "async_arm", "kind", "steady", "iterations", "wall_sync_s", "wall_async_s", "sync_stall_s",
        "saved_s", "async_stall_s", "sync_stall_per_iter_ms", "async_stall_per_iter_ms", "drop", "quiet_diff_s",
        "restore_diff_s")} | dict(fwd=p["forward"]["slowdown"], fwd_quiet=p["forward"]["quiet"]["ratio"])
        for p in S["pairs"]],
        stager={i: v["stager"] for i, v in S["per_arm"].items()},
        bitwise={k: {kk: v.get(kk) for kk in ("equal", "requests", "y1", "d1", "exports", "logits",
                                               "exports_missing", "logits_missing")}
                 for k, v in S["bitwise"].items()}, noise=S["noise"], P=S.get("P"),
        restore_selftest=S["restore_selftest"]), default=str), flush=True)
    v = S["verdict"]["verdict"]
    return 0 if v in ("GO", "NO-GO", "KILL") and rc == 0 else 1


if __name__ == "__main__":
    main_guard(main)
