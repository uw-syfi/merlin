"""One engine rank of a replica: `python -m merlin.serving.glm5_flash.service.worker ...` (spawned by the frontend, one process per
logical core, its Neuron environment already set by the frontend).

Every rank builds one `Engine` (all layers), runs the startup self-test of the new device paths (`selftest`: the
decode-MoE NKI kernel at M 32 / 64, the DSA decode with the pooled-key cache at B 8 / 16 and the fused decode mHC
kernels at 1 / 2 / 8 / 16 rows, on its own shard, no collectives; any failure exits the rank with a distinct code),
warms every compiled shape twice (decode at full width with distinct tokens), runs the determinism self-test (round 13,
`selftest.run_determinism`: the same prefill chunk into slots 1..16 and the same decode step at B 16 / B 8 run twice
from identical states, through the production launches, must give bitwise equal streams and ids on every rank of the
replica; a failure exits every rank with the case's code), times the bucket-16 probe steps (rank 0 picks the per-group
row cap 16 or 8 against GLM_C128_MAX_STEP_MS, 70 ms by default since plan 37, and broadcasts it), then runs the
replicated step loop:

    plan = sched.plan()                       identical on every rank (same events, same ids, same order)
    handle = engine.<kind>_launch(plan)       enqueue the step's regions
    events = exchange(leader events)          gloo broadcast from the leader while the device executes
    ids = engine.collect(handle)              greedy ids of every DP group (r_combine gives them to every rank)
    sched.apply_tokens(plan, ids); sched.apply_events(events)

Plan 4 (i15), pipelined decode (settings.DECODE_PIPELINE, on unless GLM_DECODE_PIPELINE=0): after a decode step n is
launched (or taken over as the step in flight) and before it is collected, `sched.plan_next(plan)` plans step n+1 from
host-known state and `pipeline.decode_launch_fb` launches it with its tokens gathered on device from step n's output;
then the exchange, collect(n), apply_tokens(n), apply_events. Step n+1 is the next iteration's step (no plan()). A
row ending at step n on EOS (or cancelled meanwhile) rides step n+1 as a zombie whose token is dropped; a prefill, the
first decode step of a wave and a decode-bucket change are planned synchronously after the in-flight step is collected.
Warm-up adds one pipelined step pair per decode bucket (the embed_fb region), and the determinism self-test a
pipelined-vs-synchronous case (`determinism_pipeline`).

Rank 0 is the leader: it receives add / cancel / stop from the frontend, holds adds until its replica is empty and
either they fill a whole wave or, once as many are held as the previous wave started with, the wave quiet window has
passed (capped; decode-protected waves), broadcasts at least once a second while idle, and reports tokens, warm-up
progress and step statistics back to the frontend.
"""

from __future__ import annotations

import argparse
import collections
import ctypes
import gc
import os
import pickle
import signal
import statistics
import sys
import time
import traceback

from . import loop_timing, pd_roles, pd_sched, pd_xfer, selftest
from . import settings as S
from .link import LeaderLink
from .scheduler import DecodeRow, Plan, PrefillChunk, ReplicaScheduler, rows_key, xhalf_items

# Self-test failures exit with selftest.exit_code(test, kind) (20-37; round 9's kda_prefill 39-41; round 10's
# kda_vs_torch 42-44; round 11's kda_decode_vs_torch 45-47; round 13's determinism_prefill 48-50,
# determinism_decode_b16 51-53, determinism_decode_b8 54-56; round 14's dsa_front_vs_torch 57-59; round 17's
# mhc_norm_vs_torch 60-62; round 16's moe_prefill_m4096 63-65 and moe_prefill_m16384 66-68, merged in round 18; plan
# 6's dsa_prefill 69-71; plan 4 (i15)'s determinism_pipeline 72-74) or selftest.SETUP_CODE (38) instead.
EXIT_CODES = {"init": 11, "engine": 12, "serve": 13, "warmup": 14, "selftest": selftest.SETUP_CODE}


def _die_with_parent(parent: int) -> None:
    """SIGKILL this rank when the frontend dies (the evaluator signals the whole process group anyway)."""
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except OSError:
        pass
    if parent and os.getppid() != parent:
        os._exit(EXIT_CODES["init"])


def _logger(tag: str):
    t0 = time.time()

    def log(*a):
        print(f"[{time.time() - t0:8.1f}s {tag}]", *a, flush=True)

    return log


def build_engine(ecfg, rank: int, world: int, log):
    if S.stub_enabled():
        from .stub import StubEngine

        log(f"TEST STUB ENGINE ({S.STUB_FLAG}=1): no model, no Neuron device")
        return StubEngine(ecfg, rank, world, log=log)
    from merlin.serving.glm5_flash.neuron.engine.engine import Engine

    # gpu-mtp plan 4 stage 3d: the request caches come after the startup self-tests (Engine.alloc_pools)
    # the latency layout's MTP accept protocol (the "dp" verify takes the scheduler's)
    spec = S.spec_config() if ecfg.decode_layout == "l64" and ecfg.mtp_k else None
    return Engine(ecfg, rank, world, log=log, defer_pools=True, spec=spec)


def full_width_rows(ecfg, B: int, C: int, salt: int = 0) -> list[list[DecodeRow]]:
    """A decode batch filling bucket B in every DP group on scratch slot 0 at position C - 1, every row with a distinct
    token id (so the MoE routing spreads over the experts as it does under load). The latency decode layout
    (decode_layout "l64"): its row bucket (`ecfg.l64_rows`), row i in scheduler group i % pgroups, scratch slot 0; with
    its MTP (`mtp_k` = k) at C - 4k - 3 (`l64_spec_warm_off`), so that the speculative iteration's launches run at
    bucket C."""
    if ecfg.decode_layout == "l64":
        R, G = ecfg.l64_rows, ecfg.pgroups
        pos = C - 1 - l64_spec_warm_off(ecfg)
        out = [[] for _ in range(G)]
        for i in range(R):
            tok = 1000 + (7919 * salt) % 150000 if R == 1 else 1000 + (7919 * i + 104729 * salt) % 150000
            out[i % G].append(DecodeRow(0, pos, tok))
        return out
    return [[DecodeRow(0, C - 1, 1000 + (7919 * (g * B + i) + 104729 * salt) % 150000) for i in range(B)]
            for g in range(ecfg.dp)]


def l64_spec_warm_off(ecfg) -> int:
    """How far below a context bucket's last position a latency-layout MTP warm-up row sits: a step at committed
    length p launches the iteration at p (context bucket from p + 2k - 1, its last MTP position) and the one ahead
    (from p + 3k), so p = C - 4k - 2 runs both at bucket C. 0 without the latency layout's MTP."""
    k = ecfg.mtp_k if ecfg.decode_layout == "l64" else 0
    return 4 * k + 2 if k else 0


def pipeline_launcher(eng):
    """Plan 4: the pipelined decode launch fb(batches, prev_handle, src_rows) of this engine, or None when the
    pipeline is off (GLM_DECODE_PIPELINE=0) or the latency layout runs its speculative loop (one iteration in flight
    inside the engine; each decode step returns its committed tokens). Plan 10: None on the prefill-only layout (it
    never decodes)."""
    if not S.DECODE_PIPELINE or eng.l64spec is not None or getattr(eng.ecfg, "pd_prefill", False):
        return None
    if S.stub_enabled():
        return eng.decode_launch_fb
    import functools

    from merlin.serving.glm5_flash.neuron.engine import pipeline

    return functools.partial(pipeline.decode_launch_fb, eng)


_DEFAULT = object()  # warmup / serve: fb not given -> pipeline_launcher(eng)


def spec_full_plan(ecfg, B: int, C: int, salt: int = 0, mode: str = "real", solo: bool = False) -> Plan:
    """gpu-mtp plan 4: a fresh spec iteration plan filling B verify rows (B / n blocks of n = k + 1 rows) in every DP
    group on scratch slot 0 (KDA slots 0) at positions C - n .. C - 1, every row with a distinct token (the MoE routing
    spreads as under load); warm-up / cap probe / self-tests. uc-c1 plan 4: solo, the solo form (shape ("spec", B, C,
    "solo")): only block 0 live in every group."""
    n = ecfg.spec_n
    P = B // n
    tok = lambda g, i, r: 1000 + (7919 * ((g * B + n * i + r) + 104729 * salt)) % 150000  # noqa: E731
    live = (1,) + (0 if solo else 1,) * (P - 1)
    sp = {"live": [live] * ecfg.dp, "slots": [(0,) * P] * ecfg.dp,
          "kall": [((0,) * ecfg.kda_ring,) * P] * ecfg.dp,
          "a_in": [(0,) * P] * ecfg.dp, "use": [(1 if mode == "synthetic" else 0,) * P] * ecfg.dp,
          "tail": [(0,) * P] * ecfg.dp, "planned": [0, 0], "base": [(0,) * P] * ecfg.dp,
          "fresh": [tuple((C - n,) + tuple(tok(g, i, r) for r in range(n)) + (0,) for i in range(P))
                    for g in range(ecfg.dp)]}
    return Plan("spec", [[None] * P for _ in range(ecfg.dp)], None, ("spec", B, C) + (("solo",) if solo else ()),
                spec=sp)


def _release_quiet() -> None:
    """gpu-mtp plan 4 stage 3d: `runtime.release_cached` (no log line) before a step that may load a new NEFF."""
    from merlin.serving.glm5_flash.neuron import runtime as rt

    rt.release_cached()


def warmup(eng, ecfg, link, log, fb=_DEFAULT):
    """Run every shape the scheduler can emit, twice (compile/load, then a steady-state timing), on scratch slot 0;
    decode shapes at full width with distinct tokens. Plan 4: with `fb`, each pass also runs one pipelined step pair
    per decode bucket (a step, then a step fed on device from it: the embed_fb region at (B, B))."""
    shapes = S.warm_shapes(ecfg)
    total, done, timing = 2 * len(shapes), 0, {}
    if fb is _DEFAULT:
        fb = pipeline_launcher(eng)
    for rep in (0, 1):
        for shape in shapes:
            kind, X, C = shape[:3]
            solo = len(shape) > 3 and shape[3] == "solo"  # uc-c1 plan 4: a solo verify form
            if rep == 0 and not S.stub_enabled():  # stage 3d: the first pass loads each shape's NEFFs
                _release_quiet()
            t0 = time.perf_counter()
            if kind == "prefill":
                ids = [(1000 + 7919 * i) % 150000 for i in range(X)]
                st0 = C - X
                if ecfg.prefill_shape([(st0, X)]) != (X, C):  # AgentX stage 1b: a small bucket below the long range
                    st0 = C - max(ecfg.prefill_buckets)
                h = eng.prefill_launch([PrefillChunk(0, st0, ids) for _ in range(ecfg.pgroups)])
            elif kind == "spec":  # gpu-mtp plan 4: one fresh iteration (verify + acceptance + MTP draft)
                h = eng.spec_launch(spec_full_plan(ecfg, X, C, salt=rep, solo=solo))
            else:
                h = eng.decode_launch(full_width_rows(ecfg, X, C, salt=rep))
            if tuple(h.shape) != tuple(shape):
                raise RuntimeError(f"warm-up launched {h.shape}, expected {shape}")
            eng.spec_read(h) if kind == "spec" else eng.collect(h)
            dt = time.perf_counter() - t0
            done += 1
            Xs = f"{X}s" if solo else X
            if rep:
                timing[f"{kind}_{Xs}x{C}"] = round(dt * 1e3, 2)
            log(f"warm {done}/{total}: {kind} {Xs}x{C} pass {rep}: {dt * 1e3:.1f} ms")
            if link:
                link.send(("warm", done, total, f"{kind} {Xs}x{C} pass {rep}", round(dt, 3)))
        if getattr(ecfg, "dp_spec", False):  # gpu-mtp plan 4: pipelined iteration pairs (the prep region's src shapes)
            Cw = ecfg.context_buckets[-1]
            pairs = [(B, B) for B in ecfg.spec_rows] + [(max(ecfg.spec_rows), min(ecfg.spec_rows))]
            Bs = getattr(ecfg, "spec_solo_rows", 0)
            if Bs:  # uc-c1 plan 4: the solo form after itself, and the transitions to / from the full form
                pairs += [(f"{Bs}s", f"{Bs}s"), (f"{Bs}s", Bs), (Bs, f"{Bs}s")]
            for B0, B1 in dict.fromkeys(pairs):  # c64-mtp plan 1: one spec bucket -> one pair
                t0 = time.perf_counter()
                p0 = spec_full_plan(ecfg, int(str(B0).rstrip("s")), Cw, salt=rep, solo=str(B0).endswith("s"))
                p1 = spec_full_plan(ecfg, int(str(B1).rstrip("s")), Cw, salt=rep, solo=str(B1).endswith("s"))
                h = eng.spec_launch(p0)
                h2 = eng.spec_launch(p1, h)
                eng.spec_read(h)
                eng.spec_read(h2)
                dt = time.perf_counter() - t0
                if rep:
                    timing[f"spec_pipelined_{B0}_{B1}"] = round(dt * 1e3, 2)
                log(f"warm pipelined spec {B0} -> {B1} rows pass {rep}: {dt * 1e3:.1f} ms")
                if link:
                    link.send(("warm", done, total, f"pipelined spec {B0}->{B1} pass {rep}", round(dt, 3)))
        if fb is not None:  # (with MTP: at the determinism cases' plain decode context, the only plain shapes)
            Cp = ecfg.decode_shape(1, ecfg.prefill_buckets[-1])[1] if getattr(ecfg, "dp_spec", False) else ecfg.context_buckets[-1]
            for B in ecfg.decode_buckets:
                t0 = time.perf_counter()
                rows = full_width_rows(ecfg, B, Cp, salt=rep)
                h = eng.decode_launch(rows)
                h2 = fb(rows, h, [list(range(len(r))) for r in rows])
                if tuple(h2.shape) != ("decode", B, Cp):
                    raise RuntimeError(f"warm-up pipelined launch {h2.shape}")
                eng.collect(h)
                eng.collect(h2)
                dt = time.perf_counter() - t0
                if rep:
                    timing[f"decode_pipelined_{B}x2"] = round(dt * 1e3, 2)
                log(f"warm pipelined decode {B} rows x 2 steps pass {rep}: {dt * 1e3:.1f} ms")
                if link:
                    link.send(("warm", done, total, f"pipelined decode {B} pass {rep}", round(dt, 3)))
    if getattr(ecfg, "kda_snaps", 0) and hasattr(eng, "run_ops"):  # AgentX stage 1: the prefix-cache op regions
        for rep in (0, 1):  # (scratch to scratch in every group: arena page 0, KDA slot 0, snapshot slot 0)
            t0 = time.perf_counter()
            eng.run_ops([[("copy", (0,), (0,)), ("snap", 0, 0), ("restore", 0, 0)] for _ in range(ecfg.dp)], sync=True)
            dt = time.perf_counter() - t0
            if rep:
                timing["prefix_ops"] = round(dt * 1e3, 2)
            log(f"warm prefix-cache ops (copy, snap, restore) pass {rep}: {dt * 1e3:.1f} ms")
            if link:
                link.send(("warm", done, total, f"prefix-cache ops pass {rep}", round(dt, 3)))
        if S.host_tier_bytes() and hasattr(eng, "run_ops"):  # plan 2: the host tier's regions, 1-2 pages per rank
            from .prefix_cache import HOST_PAGES

            cp = int(getattr(ecfg, "arena_cp", 1) or 1)
            for rep in (0, 1):  # (a round trip of the empty arena's first pages: the same bits written back; the
                t0 = time.perf_counter()  # fill_snap keeps the host entry (plan 8), the hdrop frees it)
                for k in range(1, HOST_PAGES + 1):
                    pages = tuple(range(k * cp))
                    eng.run_ops([[("spill", -1, 0, pages), ("fill", -1, 0, pages), ("spill_snap", -1, 0),
                                  ("fill_snap", -1, 0), ("hdrop", -1)] for _ in range(ecfg.dp)], sync=True)
                dt = time.perf_counter() - t0
                if rep:
                    timing["host_tier_ops"] = round(dt * 1e3, 2)
                log(f"warm host-tier ops (spill / fill 1-{HOST_PAGES} pages, snapshot) pass {rep}: {dt * 1e3:.1f} ms")
                if link:
                    link.send(("warm", done, total, f"host-tier ops pass {rep}", round(dt, 3)))
    if ecfg.prefill_xhalf:  # the cross-half wavefront prefill's transfer regions (two passes, scratch slot 0)
        T = ecfg.prefill_buckets[-1]
        for rep in (0, 1):
            if rep == 0:  # (the transfer regions' NEFFs load here)
                _release_quiet()
            t0 = time.perf_counter()
            eng.collect(eng.prefill_launch(xhalf_items(ecfg, 0, 2 * T - 1 - 300 * rep)))
            dt = time.perf_counter() - t0
            if rep:
                timing["prefill_xhalf"] = round(dt * 1e3, 2)
            log(f"warm cross-half wavefront prefill pass {rep}: {dt * 1e3:.1f} ms")
            if link:
                link.send(("warm", done, total, f"prefill xhalf pass {rep}", round(dt, 3)))
    return set(shapes), timing


def cap_probe(eng, ecfg, rank: int, log) -> tuple[int, dict]:
    """Time S.CAP_PROBE_STEPS steady full-width decode steps of each S.CAP_PROBE_SHAPES shape (every rank runs them:
    the steps carry collectives), pick the per-group row cap from rank 0's medians (S.row_cap) and broadcast it over
    the replica's gloo world. -> (cap, basis) with rank 0's samples and medians."""
    import torch
    import torch.distributed as dist

    samples = {}
    for kind, B, C in S.CAP_PROBE_SHAPES:
        ms = []
        for i in range(S.CAP_PROBE_STEPS):
            t0 = time.perf_counter()
            if kind == "spec":  # gpu-mtp plan 4: one full-width spec iteration, launch to info read
                h = eng.spec_launch(spec_full_plan(ecfg, B, C, salt=2 + i))
            else:
                h = eng.decode_launch(full_width_rows(ecfg, B, C, salt=2 + i))
            if tuple(h.shape) != (kind, B, C):
                raise RuntimeError(f"cap probe launched {h.shape}, expected {(kind, B, C)}")
            eng.spec_read(h) if kind == "spec" else eng.collect(h)
            ms.append(round((time.perf_counter() - t0) * 1e3, 2))
        samples[f"{kind}_{B}x{C}"] = ms
    medians = {k: round(statistics.median(v), 2) for k, v in samples.items()}
    t = torch.tensor([S.row_cap(list(medians.values())) if rank == 0 else 0], dtype=torch.int64)
    dist.broadcast(t, src=0)
    cap = int(t[0])
    if cap not in S.ROW_CAPS:
        raise RuntimeError(f"row cap {cap} not in {S.ROW_CAPS}")
    log(f"cap probe: medians {medians} (max {S.C128_MAX_STEP_MS:g} ms) -> row cap {cap} per DP group "
        f"(rank 0 decides; this rank's samples {samples})")
    return cap, dict(row_cap=cap, medians_ms=medians, samples_ms=samples, max_step_ms=S.C128_MAX_STEP_MS,
                     rule=S.CAP_RULE)


def replica_failures(n_local: int) -> int:
    """Round 13 (the determinism self-test's combine): the sum of every rank's local failure count over the replica's
    gloo world (CPU tensors)."""
    import torch
    import torch.distributed as dist

    t = torch.tensor([int(n_local)], dtype=torch.int64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return int(t[0])


def _release(log, after: str) -> None:
    """gpu-mtp plan 4 stage 3d: free the caching allocator's cached segments after the self-tests / warm-up (their
    tensors are gone; the cache would otherwise keep their sizes' segments)."""
    if S.stub_enabled():
        return
    from merlin.serving.glm5_flash.neuron import runtime as rt

    ran = rt.release_cached()
    log(f"released cached device memory after {after} ({'ok' if ran else 'no allocator call'})")


def free_hbm_probe(eng, log) -> float | None:
    """AgentX stage 0 (opt-in, GLM_FREE_HBM_PROBE=1; c64 plan 10: always on a profile with min_free_hbm_gb): this
    rank's free HBM after warm-up, by allocate-until-refused
    (256 / 64 / 16 MiB device tensors after `runtime.release_cached`), freed again -> GiB (None when off / stub)."""
    on = os.environ.get("GLM_FREE_HBM_PROBE", "") == "1" or S.profile().min_free_hbm_gb is not None
    if not on or S.stub_enabled():
        return None
    import torch

    from merlin.serving.glm5_flash.neuron import runtime as rt

    rt.release_cached()
    held, n, t = [], 0, None
    for size in (256 << 20, 64 << 20, 16 << 20):
        while n < (30 << 30):
            try:
                t = torch.zeros(size, dtype=torch.uint8, device=eng.dev)
                t.reshape(-1)[:1].cpu()
            except Exception as ex:  # noqa: BLE001 - the refusal ends this step size
                log(f"free HBM probe: {size >> 20} MiB refused after {n / 2**30:.3f} GiB ({str(ex)[:120]})")
                break
            held.append(t)
            n += size
    del held, t  # (t: the last block, or the one refused at its read; still held, its segment would stay cached)
    rt.release_cached()
    log(f"free HBM probe: {n / 2**30:.3f} GiB free after warm-up")
    return round(n / 2**30, 3)


def check_free_hbm(free_all: list | None, prof, log) -> None:
    """c64 plan 10: every rank's free HBM after warm-up (GiB, in rank order: every rank holds the same list, so all of
    them raise or none) against the profile's floor (Profile.min_free_hbm_gb)."""
    floor = prof.min_free_hbm_gb
    if floor is None or free_all is None:
        return
    log(f"free HBM after warm-up: min {min(free_all):.3f} GiB (floor {floor:g}); per rank {free_all}")
    low = {r: f for r, f in enumerate(free_all) if f < floor}
    if low:
        raise RuntimeError(f"profile {prof.name}: less than {floor:g} GiB of HBM free after warm-up on rank(s) {low}")


def replica_gather(value) -> list:
    """Round 13 (the determinism self-test's informational group check): every rank's small picklable `value` over the
    replica's gloo world, in rank order."""
    import torch.distributed as dist

    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, value)
    return out


class Exchange:
    """Per-step event batch: rank 0 broadcasts a pickled list over the replica's gloo world (CPU tensors)."""

    def __init__(self, rank: int):
        import torch
        import torch.distributed as dist

        self.torch, self.dist, self.rank = torch, dist, rank
        self.n = torch.zeros(1, dtype=torch.int64)

    def __call__(self, events: list | None) -> list:
        torch, dist = self.torch, self.dist
        payload = pickle.dumps(events, protocol=pickle.HIGHEST_PROTOCOL) if (self.rank == 0 and events) else b""
        self.n[0] = len(payload)
        dist.broadcast(self.n, src=0)
        k = int(self.n[0])
        if k == 0:
            return []
        if self.rank == 0:
            dist.broadcast(torch.frombuffer(bytearray(payload), dtype=torch.uint8), src=0)
            return events
        buf = torch.empty(k, dtype=torch.uint8)
        dist.broadcast(buf, src=0)
        return pickle.loads(buf.numpy().tobytes())


class StepTimer:
    """Leader-side O(1) per-step counters (host clocks only, no device syncs)."""

    def __init__(self):
        self.dec_n = self.gap_n = self.wait_n = self.pre_n = 0
        self.dec_sum = self.gap_sum = self.wait_sum = self.pre_sum = 0.0
        self.dec_hist: dict[int, int] = {}  # 0.1 ms bins
        self.dec_ctx: dict[int, list] = {}  # decode context bucket -> [steps, ms sum]
        self.dec_rc: dict[tuple, list] = {}  # uc-c1 plan 3: (row bucket, context bucket) -> [steps, ms sum]
        self.t_ids = None
        self.prev = None

    def record(self, kind: str, t_launch: float, t_collect: float, t_ids: float, ctx: int = 0, rows: int = 0) -> None:
        ms = (t_ids - t_launch) * 1e3
        if kind in ("decode", "spec"):
            self.dec_n += 1
            self.dec_sum += ms
            b = int(ms * 10)
            self.dec_hist[b] = self.dec_hist.get(b, 0) + 1
            c = self.dec_ctx.get(ctx)
            if c is None:
                c = self.dec_ctx[ctx] = [0, 0.0]
            c[0] += 1
            c[1] += ms
            c = self.dec_rc.get((rows, ctx))
            if c is None:
                c = self.dec_rc[(rows, ctx)] = [0, 0.0]
            c[0] += 1
            c[1] += ms
            self.wait_n += 1
            self.wait_sum += (t_ids - t_collect) * 1e3
            if self.prev in ("decode", "spec"):
                self.gap_n += 1
                self.gap_sum += (t_launch - self.t_ids) * 1e3
        else:
            self.pre_n += 1
            self.pre_sum += ms
        self.t_ids, self.prev = t_ids, kind

    def idle(self) -> None:
        self.prev = None

    def snapshot(self) -> dict:
        return dict(dec_n=self.dec_n, dec_sum=self.dec_sum, dec_hist=dict(self.dec_hist), gap_n=self.gap_n,
                    gap_sum=self.gap_sum, wait_n=self.wait_n, wait_sum=self.wait_sum, pre_n=self.pre_n,
                    pre_sum=self.pre_sum, dec_ctx={c: tuple(v) for c, v in self.dec_ctx.items()},
                    dec_rc={k: tuple(v) for k, v in self.dec_rc.items()})


class PhaseClock:
    """glm-agentx-uc-c64 plan 10: where the step loop's wall time goes. `lap(phase)` charges the time since the previous
    lap to `phase`, so the phases partition the loop's wall time: nothing is unattributed. Host clocks only (one
    perf_counter call and two list updates per lap, always on, on every rank); the leader reports the totals with its
    link counters (/state replicas[].phases: seconds and laps since serving began).

    idle: the exchange of an iteration without a step (it blocks up to 1 s for a message); plan; ops: the plan's
    prefix-cache ops (`run_ops`: host-tier copies, snapshots); launch; pump: the hand-off's pieces; exchange; late: the
    late exchange; collect; apply: apply_tokens and the leader's report; events: apply_events, the exports it begins
    and the leader's report (the hand-off's own counters split it: xfer.event_ops_s, export_launch_s, ...)."""

    PHASES = ("idle", "plan", "ops", "launch", "pump", "exchange", "late", "collect", "apply", "events")
    IDLE, PLAN, OPS, LAUNCH, PUMP, EXCHANGE, LATE, COLLECT, APPLY, EVENTS = range(len(PHASES))

    __slots__ = ("t", "s", "n")

    def __init__(self):
        self.s, self.n = [0.0] * len(self.PHASES), [0] * len(self.PHASES)
        self.t = time.perf_counter()

    def lap(self, phase: int) -> None:
        t = time.perf_counter()
        self.s[phase] += t - self.t
        self.n[phase] += 1
        self.t = t

    def snapshot(self) -> dict:
        return dict(s={p: round(v, 6) for p, v in zip(self.PHASES, self.s)}, n=dict(zip(self.PHASES, self.n)))


class _StepTime:
    """Plan 42 step 3: one step key's step times (launch to ids, s) on the leader (Leader.step_key): the running
    average the late exchange is timed by (EMA) and the shortest of the last RECENT steps (its fail-safe's end)."""

    RECENT = 16
    ALPHA = 0.125

    __slots__ = ("avg", "recent")

    def __init__(self, s: float):
        self.avg = s
        self.recent = collections.deque([s], maxlen=self.RECENT)

    def add(self, s: float) -> None:
        self.avg += self.ALPHA * (s - self.avg)
        self.recent.append(s)

    def lo(self) -> float:
        return min(self.recent)


class Leader:
    """Rank 0's frontend side: wave admission gate, cancels, token and statistics reports."""

    STATS_EVERY_S = 2.0

    def __init__(self, link: LeaderLink, sched: ReplicaScheduler, log):
        self.link, self.sched, self.log = link, sched, log
        self.continuous = bool(getattr(sched, "continuous", False))  # AgentX stage 0: no wave gate
        self.held: list[tuple[float, tuple]] = []  # adds not yet released to the replica: (arrival, event)
        self.capacity = sched.wave_capacity()  # held adds that fill a whole wave: released at once
        self.expect = 0  # adds the previous wave started with: a closed loop replaces them, so wait for as many
        self.last_arrival = 0.0
        self.idle_since = time.monotonic()
        self.was_idle = True
        self.timer = StepTimer()
        self.t_stats = 0.0
        self.lm = getattr(link, "meter", None)  # plan 42: the link's counters (link.LinkMeter; test links have none)
        self.steps: dict = {}  # plan 42 step 3: step_key -> _StepTime (the late exchange's timing)
        self.late_run = None  # (launch, shortest step, decode s) of the step's late exchange, for its overrun
        self.phases: PhaseClock | None = None  # c64 plan 10: the step loop's phase times (`serve` sets it)

    # ------------------------------------------------------------------ admission gate
    def _deadline(self) -> float | None:
        """When the held adds may start a wave: the replica must be empty; then at once if they fill a whole wave,
        else once quiet (no arrival) for WAVE_QUIET_S after both the replica emptied and the last arrival, capped at
        WAVE_CAP_S after the wave could first start. While fewer adds are held than the previous wave started with
        (a closed-loop client replaces each finished request; the last replacement arrives only after the replica
        emptied), there is no quiet window: the wave waits for them up to the cap."""
        if self.held and self.continuous:  # AgentX stage 0: every add goes to the scheduler at once (it admits when a
            return 0.0  # slot and arena room are free)
        if not self.held or not self.sched.idle():
            return None
        n = len(self.held)
        if n >= self.capacity:
            return 0.0
        first = max(self.held[0][0], self.idle_since)
        if n < self.expect:
            return first + S.WAVE_CAP_S
        return min(max(self.last_arrival, self.idle_since) + S.WAVE_QUIET_S, first + S.WAVE_CAP_S)

    def _absorb(self, msgs, out: list) -> None:
        lm = self.lm
        for m in msgs:
            if lm is not None:
                lm.take(m)  # plan 42: the frame's link record joins this step's batch (an add's: once released)
            kind = m[0]
            if kind == "add":
                now = time.monotonic()
                self.held.append((now, m))
                self.last_arrival = now
            elif kind == "cancel":
                for i, (_, a) in enumerate(self.held):
                    if a[1] == m[1]:
                        del self.held[i]
                        if lm is not None:
                            lm.held.pop(m[1], None)
                        self.link.send(("freed", [m[1]]))
                        break
                else:
                    out.append(m)
            elif kind == "stop":
                out.append(m)
            elif kind.startswith("pd_"):  # glm-agentx-uc-c32 plan 15: the router's hand-off steps (pd_sched.py)
                out.append(m)

    def events(self, idle: bool, limit: int | None = None) -> list:
        """This step's event batch. Busy: drain without blocking. Idle: wait for a message, the wave deadline or the
        1 s keep-alive (non-leaders block in the broadcast meanwhile). limit (plan 42 step 3, the late exchange): read
        at most `limit` bytes of the link."""
        out: list = []
        lm = self.lm
        if lm is not None:
            lm.begin(not idle)  # plan 42: one exchange
        t_end = time.monotonic() + (1.0 if idle else 0.0)
        while True:
            wait = 0.0
            if idle and not out:
                dl = self._deadline()
                wait = max(0.0, min(t_end, dl if dl is not None else t_end) - time.monotonic())
            self._absorb(self.link.recv(wait) if limit is None else self.link.recv(wait, limit=limit), out)
            dl = self._deadline()
            now = time.monotonic()
            if dl is not None and now >= dl:
                self._release(now)
                if lm is not None:
                    lm.release(m[1] for _, m in self.held)
                out.extend(m for _, m in self.held)
                self.held.clear()
            if out or not idle or now >= t_end:
                if lm is not None:
                    lm.end()
                return out

    def _release(self, now: float) -> None:
        """Record the wave's size (the next wave waits for as many, see `_deadline`; a smaller wave after the cap
        lowers it) and log one line per wave start (O(1) per wave): size, reason and timing of the release."""
        if self.continuous:
            return
        n = len(self.held)
        why = "full" if n >= self.capacity else (
            "cap" if now >= max(self.held[0][0], self.idle_since) + S.WAVE_CAP_S else "quiet")
        self.expect = min(n, self.capacity)
        self.log(f"wave release: {n} adds ({why}) {(now - self.idle_since) * 1e3:.0f} ms after the replica emptied, "
                 f"{(now - self.held[0][0]) * 1e3:.0f} ms after the first, {(now - self.last_arrival) * 1e3:.0f} ms "
                 "after the last arrival")

    # ------------------------------------------------------------------ reports
    def _cached(self) -> None:
        """AgentX stage 1: the admitted requests' reuse points (usage cached_tokens), before any of their tokens."""
        log = getattr(self.sched, "admit_log", None)
        if log:
            if STEP_LOG:
                self.log(f"admitted (rid, cached tokens): {log} free {self.sched.arena_free()}")
            self.link.send(("cached", list(log)))
            log.clear()
        for m in getattr(self.sched, "take_reports", tuple)():  # glm-agentx-uc-c32 plan 15: a P/D pool's hand-off
            self.link.send(m)

    @staticmethod
    def step_key(plan) -> tuple:
        """Plan 42 step 3: the step-time population of a plan: its shape and whether it runs prefix-cache ops (a
        host-tier reload or a snapshot copy lengthens a step: a step without ops is timed by steps without ops)."""
        return plan.shape, bool(plan.ops)

    def late_events(self, plan, t_launch: float) -> list:
        """Plan 42 step 3: the prefill pool's late exchange of the step in flight (every rank exchanges, see serve):
        the frames that arrived since the step's first exchange, read at t_launch (time.perf_counter() of the launch)
        + LATE_FRAC x the running-average step time of the plan's `step_key` (or of its shortest recent step, `lo`,
        when shorter) and applied with the step's batch. Fail-safe (the late exchange delays collect only if it
        outlasts the device step): an empty batch at once while the key has fewer than LATE_MIN_STEPS steps or
        averages under LATE_FLOOR_MS; the link's pending bytes read only if LATE_COST_MS + LATE_NS_PER_BYTE each still
        ends by `end`, LATE_GUARD_MS before t_launch + lo (else they wait for the next step's exchange), and at most
        those bytes (no frame that arrives meanwhile)."""
        lm, est, perf = self.lm, self.steps.get(self.step_key(plan)), time.perf_counter
        if est is None or len(est.recent) < S.LATE_MIN_STEPS or est.avg * 1e3 < S.LATE_FLOOR_MS:
            if lm is not None:
                lm.n_late_skip += 1
            return []
        lo = est.lo()
        end = t_launch + lo - S.LATE_GUARD_MS / 1e3
        cost = S.LATE_COST_MS / 1e3
        dt = t_launch + S.LATE_FRAC * min(est.avg, lo) - perf()
        if dt > 0:
            time.sleep(dt)
        t0 = perf()
        self.late_run = (t_launch, lo, 0.0)
        if lm is not None:
            lm.n_late += 1
        queued, partial = self.link.pending()
        if not queued:
            return []
        if t0 + cost + (queued + partial) * S.LATE_NS_PER_BYTE * 1e-9 > end:
            if lm is not None:
                lm.n_late_budget += 1
            return []
        if lm is not None:
            lm.late = True
        out = self.events(False, limit=queued)
        if lm is not None:
            lm.late = False
        self.late_run = (t_launch, lo, perf() - t0)  # (the read and decode: about every rank's decode of the batch)
        return out

    def after_step(self, plan, toks, t_launch: float, t_collect: float, t_ids: float) -> None:
        self.timer.record(plan.kind, t_launch, t_collect, t_ids, plan.shape[2], rows_key(plan.shape))
        key = self.step_key(plan)  # plan 42 step 3: the step times the late exchange is timed by
        st = self.steps.get(key)
        if st is None:
            self.steps[key] = _StepTime(t_ids - t_launch)
        else:
            st.add(t_ids - t_launch)
        if self.late_run is not None:  # (its late exchange: how far past the shortest step's end it may have held
            t0, lo, dec = self.late_run  # collect, and how long collect still waited for the device)
            self.late_run = None
            if self.lm is not None:
                w = 1e3 * (t_ids - t_collect)
                self.lm.overrun(max(0.0, 1e3 * (t_collect + dec - t0 - lo)), w, w < S.LATE_HELD_MS)
        if STEP_LOG and (plan.kind == "prefill" or plan.ops or any(f is not None for _, _, f in toks)):
            # AgentX stage 1 diagnostics (GLM_STEP_LOG=1): prefill steps, steps with prefix-cache ops, finishes
            items = [(it.start, len(it.ids), it.base) if it is not None else None for it in plan.items] \
                if plan.kind == "prefill" else None
            self.log(f"step {plan.kind} {plan.shape} {(t_ids - t_launch) * 1e3:.1f} ms items {items} ops {plan.ops} "
                     f"finished {[r for r, _, f in toks if f is not None]}")
        self._cached()
        if toks:
            self.link.send(("tok", toks))
        if any(f is not None for _, _, f in toks) or t_ids - self.t_stats >= self.STATS_EVERY_S:
            self.send_stats()

    def after_events(self, freed: list) -> None:
        if self.lm is not None:
            self.lm.applied()  # plan 42: this step's link frames are applied (before an idle transition's stats)
        self._cached()
        if freed:
            self.link.send(("freed", freed))
        idle = self.sched.idle()
        if idle and not self.was_idle:
            self.idle_since = time.monotonic()
            self.timer.idle()
            self.send_stats()
        self.was_idle = idle

    def send_stats(self) -> None:
        st = self.sched.stats
        d = dict(st.__dict__)
        d["decode_ctx_hist"] = dict(st.decode_ctx_hist)
        d["spec_rows_hist"] = dict(st.spec_rows_hist)
        d.update(self.timer.snapshot())
        d["running"] = self.sched.n_admitted()
        d["queued"] = len(self.held) + len(self.sched.waiting)
        d["row_cap"] = self.sched.max_rows
        if self.lm is not None:  # plan 42: the link counters since the previous stats (the frontend keeps them)
            d["link"] = self.lm.report()
        if getattr(self.sched, "arena", 0):
            d["arena_free"] = self.sched.arena_free()
        cache = getattr(self.sched, "cache", None)
        if cache is not None:  # AgentX stage 1
            d["prefix_cache"] = dict(cache.stats, idle_tokens=cache.held_idle_tokens(),
                                     entries=[len(x) for x in cache.entries],
                                     snap_free=[len(x) for x in cache.snap_free],
                                     host_entries=[len(x) for x in cache.hosts], host_used=list(cache.host_used))
        xfer = getattr(self.sched, "xfer", None)
        if xfer is not None:  # plan 37: a P/D pool leader's hand-off counters (pd_xfer.RankXfer.stats)
            d["xfer"] = dict(xfer.stats)
        if self.phases is not None:
            d["phases"] = self.phases.snapshot()
        self.link.send(("stats", d))
        self.t_stats = time.monotonic()


STEP_LOG = os.environ.get("GLM_STEP_LOG", "") == "1"  # AgentX stage 1: the leader logs prefill steps / ops / admits


def run_ops(eng, plan, log=None) -> None:
    """AgentX stage 1: the prefix-cache ops the plan carries (page copies, KDA snapshots / restores), before its step.
    log (the leader with GLM_STEP_LOG=1): one line before a prefill step or a step with ops is launched."""
    if log is not None and plan is not None and (plan.kind == "prefill" or plan.ops):
        log(f"launch {plan.kind} {plan.shape} ops {plan.ops}")
    if plan is not None and plan.ops:
        eng.run_ops(plan.ops)


def serve(eng, ecfg, rank: int, link, warmed, log, cap: int, fb=_DEFAULT) -> None:
    on_admit = eng.on_admit if S.stub_enabled() else None  # test-only: the CPU stub checks fed tokens per prompt
    spec = S.spec_config() if getattr(ecfg, "dp_spec", False) else None
    prof = S.profile()
    pcfg = S.prefix_config(ecfg, prof)
    if pcfg is not None and pcfg.get("host_bytes"):  # plan 2: the host tier's accounting units (this rank's bytes)
        pcfg["page_bytes"], pcfg["snap_bytes"] = getattr(eng, "host_unit_bytes", lambda: (1 << 20, 1 << 20))()
    role = pd_roles.role()  # glm-agentx-uc-c32 plan 15: a P/D pool's rank (pd_sched: its scheduler and hand-off)
    sched = pd_sched.scheduler_class(role)(
        ecfg, S.EOS_IDS, chunk=S.chunk(prof), max_rows=cap, warmed=warmed, on_admit=on_admit,
        wave_capacity=prof.wave_capacity(ecfg.pgroups, cap), spec=spec, continuous=prof.continuous, prefix=pcfg,
        coalesce=S.coalesce_config(prof), defer_steps=S.prefill_defer_steps(prof), xhalf=ecfg.prefill_xhalf,
        **pd_sched.pool_options(role, prof))  # (plan 41: the decode pool's admission rule)
    if role is not None:
        pd_xfer.attach_rank(sched, eng, ecfg, rank, log, on_selftest=lambda kind, text: selftest._exit(
            selftest.exit_code("pd_handoff", kind), log, True))
    if role == "decode":
        log(f"decode-only admission: {sched.admit} (Profile.decode_admit)")
    if sched.cache is not None:
        pool = sched.cache.host_pool_bytes  # plan 44: the host tier's pool-wide budget (None: per group only)
        log(f"prefix reuse on: {ecfg.kda_snaps} KDA snapshot slots per DP group, arena {ecfg.arena_tokens} tokens, "
            f"host tier {sched.cache.host_bytes / 2**30:.2f} GiB per rank (page {sched.cache.page_bytes} B, "
            f"snapshot {sched.cache.snap_bytes} B)" + ("" if pool is None else
                                                      f"; pool-wide budget {pool / 2**30:.2f} GiB per rank summed over "
                                                      f"the {sched.cache.dp} DP groups (plan 44), the host tier above "
                                                      f"each group's cap") + ("" if sched.cache.host_node_bytes is None else
                                                                  f"; {sched.cache.host_node_bytes / 2**30:.2f} GiB per "
                                                                  f"rank per NUMA node, groups on nodes "
                                                                  f"{sched.cache.host_nodes} (c64 plan 17)"))
    if sched.co_iters:
        log(f"prefill coalescing on: >= {sched.co_groups} DP groups or a chunk held {sched.co_iters} decode iterations")
    if spec is not None:
        return serve_spec(eng, sched, rank, link, log, cap)
    if fb is _DEFAULT:
        fb = pipeline_launcher(eng)
    l64spec = eng.l64spec  # the latency layout's MTP: decode steps return token lists
    if l64spec is not None:  # the synthetic accounting covers the served requests only (not the warm-up / self-tests)
        l64spec.reset_accounting()
    log(f"serving with a row cap of {cap} per DP group (wave capacity {sched.wave_capacity()}), decode steps "
        f"{'pipelined' if fb is not None else 'synchronous'}"
        + (f", MTP k {l64spec.k} on the latency layout, accept {l64spec.accept}"
           + (f" (AL {l64spec.al})" if l64spec.accept == "synthetic" else "") if l64spec is not None else ""))
    lead = Leader(link, sched, log) if rank == 0 else None
    exchange = Exchange(rank)
    pump = getattr(sched, "pump", None)  # plan 15 stage 3: a P/D pool's streamed hand-off (pd_xfer.RankXfer.pump)
    # c64 plan 10: the plan's ops run on the threaded host tier where the pool has one (host_tier.HostTier), else on eng
    ops_on = getattr(getattr(sched, "xfer", None), "host", None) or eng
    late_on = role == "prefill" and S.late_exchange(prof)  # plan 42 step 3 (the pool's role and profile: every rank)
    if late_on:
        log(f"late exchange on: at {S.LATE_FRAC:g} x the step key's average (or shortest recent) step from launch, "
            f"from {S.LATE_MIN_STEPS} steps and a {S.LATE_FLOOR_MS:g} ms average, ending {S.LATE_GUARD_MS:g} ms before "
            f"the key's shortest recent step ({S.LATE_COST_MS:g} ms + {S.LATE_NS_PER_BYTE:g} ns per pending byte)")
    perf = time.perf_counter
    gc.collect()
    gc.freeze()
    gc.disable()
    busy = False
    nxt = None  # plan 4: (plan, handle) of the pipelined decode step in flight (launched, not yet collected)
    t_ids = 0.0
    clk = PhaseClock()  # c64 plan 10
    if lead:
        lead.phases = clk
    # c64: this thread's run-queue wait, per loop; its line carries the phases too (one timing report)
    rq = loop_timing.RunQueueClock(pd_roles.role() or "both", rank, log, phases=clk)
    while True:
        if nxt is not None:  # the step launched during the previous iteration; its effective start = previous ids
            plan, h = nxt
            nxt = None
            t_launch = t_ids
        else:
            plan = sched.plan()
            clk.lap(clk.PLAN)
            if plan is not None:
                busy = True
                t_launch = perf()
                run_ops(ops_on, plan, log if (STEP_LOG and lead) else None)
                clk.lap(clk.OPS)
                h = eng.prefill_launch(plan.items) if plan.kind == "prefill" else eng.decode_launch(plan.items)
                if plan.kind == "prefill" and eng.halves > 1:  # the latency layout's prefill halves:
                    h.need_ids = plan.need_ids  # no cross-half id exchange unless a prompt's head id is used
            elif busy:  # the replica just emptied: collect cycles while nothing is in flight
                busy = False
                gc.collect()
        if fb is not None and plan is not None and plan.kind == "decode":
            np_ = sched.plan_next(plan)
            if np_ is not None:
                run_ops(eng, np_, log if (STEP_LOG and lead) else None)
                nxt = (np_, fb(np_.items, h, np_.src))
        clk.lap(clk.LAUNCH)
        moved = pump(plan is not None) if pump is not None else False  # (plan 15 stage 3: the hand-off's pieces)
        clk.lap(clk.PUMP)
        events = exchange(lead.events(plan is None and not moved) if lead else None)
        clk.lap(clk.IDLE if plan is None else clk.EXCHANGE)
        if late_on and plan is not None:  # plan 42 step 3: every rank, a step in flight; the leader times it
            late = exchange(lead.late_events(plan, t_launch) if lead else None)
            if late:
                events = events + late  # (applied after the first exchange's)
            clk.lap(clk.LATE)
        if plan is not None:
            t_collect = perf()
            ids = eng.collect(h)
            t_ids = perf()
            clk.lap(clk.COLLECT)
            if tuple(h.shape) != plan.shape:
                raise RuntimeError(f"engine launched {h.shape}, scheduler planned {plan.shape}")
            h = None
            cut0 = sched.stats.spec_truncated_tokens
            toks = sched.apply_tokens(plan, ids)
            if l64spec is not None:  # the synthetic accounting counts only the tokens actually appended
                l64spec.debit(sched.stats.spec_truncated_tokens - cut0)
            if lead:
                lead.after_step(plan, toks, t_launch, t_collect, t_ids)
            clk.lap(clk.APPLY)
        freed = sched.apply_events(events)
        if lead:
            lead.after_events(freed)
        else:
            sched.admit_log.clear()  # (only the leader reports it)
        clk.lap(clk.EVENTS)
        rq.tick(plan is not None)
        if any(ev[0] == "stop" for ev in events):
            if nxt is not None:  # never leave a launched step uncollected
                eng.collect(nxt[1])
            rq.close()
            log("stop event: leaving the step loop")
            return


def serve_spec(eng, sched, rank: int, link, log, cap: int) -> None:
    """gpu-mtp plan 4: the step loop with MTP k = 1 iterations (both accept modes alike). An iteration in flight
    (`cur`) is read one loop late: plan_spec_next + launch of the next iteration (fed on device from cur's outputs),
    the event exchange, then cur's info read, its tokens committed (apply_spec), the events applied. Prefill steps and
    a wave's first iteration (fresh, host rows) are launched only when nothing is in flight."""
    sched.reset_spec_accounting()
    if sched.cache is not None:
        log(f"prefix reuse on: {sched.e.kda_snaps} KDA snapshot slots per DP group, arena {sched.e.arena_tokens} tokens")
    log(f"serving with a row cap of {cap} per DP group (wave capacity {sched.wave_capacity()}), MTP k {sched.k} spec "
        f"iterations, accept {sched.spec['mode']} (AL {sched.spec['al']})")
    lead = Leader(link, sched, log) if rank == 0 else None
    exchange = Exchange(rank)
    pump = getattr(sched, "pump", None)  # plan 15 stage 3: a P/D pool's streamed hand-off (pd_xfer.RankXfer.pump)
    perf = time.perf_counter
    gc.collect()
    gc.freeze()
    gc.disable()
    busy = False
    cur = None  # (plan, handle, effective launch time) of the iteration in flight
    t_ids = perf()
    rq = loop_timing.RunQueueClock(pd_roles.role() or "both", rank, log)  # c64: this thread's run-queue wait, per loop
    while True:
        h = None
        if cur is not None:
            plan, h, t_launch = cur
            cur = None
        else:
            plan = sched.plan()
            if plan is not None:
                busy = True
                t_launch = perf()
                run_ops(eng, plan, log if (STEP_LOG and lead) else None)
                h = eng.prefill_launch(plan.items) if plan.kind == "prefill" else eng.spec_launch(plan)
            elif busy:
                busy = False
                gc.collect()
        nxt = None
        if plan is not None and plan.kind == "spec":
            np_ = sched.plan_spec_next(plan)
            if np_ is not None:
                run_ops(eng, np_, log if (STEP_LOG and lead) else None)
                nxt = (np_, eng.spec_launch(np_, h))
        moved = pump(plan is not None) if pump is not None else False  # (plan 15 stage 3: the hand-off's pieces,
        # after every launch of this step and before its read: their H2D copies run under the iteration)
        events = exchange(lead.events(plan is None and not moved) if lead else None)
        if plan is not None:
            t_collect = perf()
            if plan.kind == "prefill":
                toks = sched.apply_tokens(plan, eng.collect(h))
            else:
                toks = sched.apply_spec(plan, eng.spec_read(h))
            t_ids = perf()
            if tuple(h.shape) != plan.shape:
                raise RuntimeError(f"engine launched {h.shape}, scheduler planned {plan.shape}")
            h = None
            if lead:
                lead.after_step(plan, toks, t_launch, t_collect, t_ids)
        freed = sched.apply_events(events)
        if lead:
            lead.after_events(freed)
        else:
            sched.admit_log.clear()  # (only the leader reports it)
        rq.tick(plan is not None)
        if any(ev[0] == "stop" for ev in events):
            if nxt is not None:  # never leave a launched iteration unread
                eng.spec_read(nxt[1])
            rq.close()
            log("stop event: leaving the step loop")
            return
        if nxt is not None:
            cur = (nxt[0], nxt[1], t_ids)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replica", type=int, required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--master-port", type=int, required=True)
    ap.add_argument("--link-fd", type=int, default=-1)
    ap.add_argument("--parent-pid", type=int, default=0)
    args = ap.parse_args(argv)
    _die_with_parent(args.parent_pid)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)  # the evaluator's process-group SIGTERM ends a rank at once
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if os.environ.get("GLM_STACK_DUMP", "") == "1":  # diagnostics: SIGUSR1 prints every thread's stack to the log
        import faulthandler

        faulthandler.register(signal.SIGUSR1, all_threads=True)
    log = _logger(f"r{args.replica}.{args.rank}")
    link = LeaderLink(args.link_fd) if args.link_fd >= 0 else None
    if pd_roles.role() is not None:
        pd_roles.place_rank(log)  # glm-agentx-uc-c32 plan 15: a P/D rank on its device node's CPUs (before torch)
    stage = "init"
    try:
        import datetime

        import torch
        import torch.distributed as dist

        torch.set_num_threads(int(os.environ.get("GLM_RANK_THREADS", "4")))
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{args.master_port}", rank=args.rank,
                                world_size=args.world, timeout=datetime.timedelta(hours=6))
        stage = "engine"
        ecfg = S.engine_config()
        # the latency decode layout: the launch's ranks hold args.world / ecfg.world Engines (prefill halves) of
        # ecfg.world ranks each; rank r is rank r % ecfg.world of its half (erank: the Engine's, the self-tests' rank)
        assert args.world == ecfg.world * ecfg.halves, (ecfg.world, args.world)
        erank = args.rank % ecfg.world
        t0 = time.time()
        log(f"core {os.environ.get('NEURON_RT_VISIBLE_CORES')} building engine (rank {erank} of {ecfg.world}, launch "
            f"rank {args.rank} of {args.world}): {ecfg.to_dict()}")
        eng = build_engine(ecfg, erank, ecfg.world, log)
        total = 2 * len(S.warm_shapes(ecfg))
        if link:
            link.send(("warm", 0, total, "engine constructed", round(time.time() - t0, 1)))
        stage = "selftest"
        t_st = time.time()

        def st_progress(rec):  # leader: one progress message per case (keeps the stall watchdog fed); `run` sends a
            # failing case's record too, before the rank exits with its code, so the text carries the verdict
            if link:
                link.send(("warm", 0, total, selftest.progress_text(rec), rec["seconds"]))

        st = selftest.run_engine(eng, erank, ecfg.world, log, st_progress, stub=S.stub_enabled(),
                                 release=None if S.stub_enabled() else _release_quiet)
        _release(log, "self-test")
        if hasattr(eng, "alloc_pools"):
            eng.alloc_pools()  # stage 3d: the request caches, after the self-tests (build_engine defers them)
        pd_warm = None
        if pd_roles.role() is not None:  # plan 15: the hand-off regions, compiled and checked before any warm-up step
            stage = "selftest"
            pd_warm = pd_xfer.warm(eng, ecfg, erank, log, keep_staging=pd_roles.role() == "decode")
            if pd_roles.role() == "prefill" and S.profile().host_threads:  # c64 plan 10: the threaded host tier's too
                from . import host_tier

                pd_warm["host_tier"] = host_tier.warm(eng, ecfg, erank, log)
        stage = "warmup"
        t1 = time.time()
        warmed, timing = warmup(eng, ecfg, link, log)

        def det_progress(rec):  # leader: one progress message per determinism case (keeps the stall watchdog fed)
            if link:
                link.send(("warm", total, total, f"selftest {rec['name']} {'PASS' if rec['ok'] else 'FAIL'} "
                           f"({int(rec['rel_err'])} rank(s) differ)", rec["seconds"]))

        t_det = time.time()
        if not S.stub_enabled():
            _release_quiet()
        det = selftest.run_determinism(eng, ecfg, erank, log, det_progress, combine=replica_failures,
                                       gather=replica_gather, admit=eng.on_admit if S.stub_enabled() else None,
                                       stub=S.stub_enabled(), fb=pipeline_launcher(eng))
        t_det = time.time() - t_det
        prof = S.profile()
        if prof.rows_per_group is None:  # R1: the row cap from the probe
            cap, basis = cap_probe(eng, ecfg, erank, log)
        else:  # plan 27: a C<N> profile's fixed row cap; no probe (its shapes may be unwarmed, and N is fixed)
            cap = prof.rows_per_group
            basis = dict(row_cap=cap, medians_ms=None, samples_ms=None, rule=f"profile {prof.name}: fixed "
                         f"{cap} row(s) per DP group (ceil({prof.concurrency} / (replicas x dp))), no probe")
            log(f"profile {prof.name}: row cap {cap} per DP group, decode buckets {ecfg.decode_buckets}, no cap probe")
        _release(log, "warm-up")
        free_gib = free_hbm_probe(eng, log)  # AgentX stage 0 (opt-in): every rank's free HBM after warm-up
        free_all = replica_gather(free_gib) if free_gib is not None else None
        check_free_hbm(free_all, prof, log)
        dist.all_reduce(torch.zeros(1))  # CPU barrier: every rank warmed, probed and holds the cap
        log(f"warm-up and cap probe done in {time.time() - t1:.0f} s")
        if link:
            link.send(("ready", dict(engine_s=round(t_st - t0, 1), selftest_s=round(t1 - t_st, 1),
                                     warmup_s=round(time.time() - t1, 1), warm_ms=timing, row_cap=cap,
                                     cap_probe=basis, selftest=st + det, determinism_s=round(t_det, 1),
                                     weight_bytes=getattr(eng, "weight_bytes", None),
                                     pool_bytes=getattr(eng, "pool_bytes", None), free_hbm_gib=free_all,
                                     **({"pd": dict(pd_xfer.ready_info(eng, ecfg, pd_roles.role()), warm=pd_warm)}
                                        if pd_roles.role() is not None else {}))))
        stage = "serve"
        serve(eng, ecfg, args.rank, link, warmed, log, cap)
    except BaseException as exc:  # noqa: BLE001 - report, then exit with the stage's code
        log(f"FAILED in {stage}: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
        if link:
            link.send(("error", stage, f"{type(exc).__name__}: {exc}"[:2000]))
        sys.stdout.flush()
        os._exit(EXIT_CODES[stage])
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
