"""glm-agentx-uc-c32 plan 15: the P/D router (in the frontend process; no torch).

A two-pool deployment (`Profile.pd`, settings.AGENTX_UC_C32) has one prefill pool (P, pool 0) and one decode pool
(D, pool 1), each a 32-rank `frontend.Replica` whose leader speaks the link protocol (link.py) plus the P/D reports
(pd_sched.py). The router owns every request's hand-off; the frontend's HTTP side is unchanged (submit / cancel /
the token queue). Per request:

  arrive    ("add", rid, ids, max_tokens, ignore_eos, safe, salt) to P (its prefix cache picks the DP group: the
            reuse lives there; usage cached_tokens comes from P's "cached")
  prefilled P reports ("pd_ready", [handoff]) (pd_sched.Handoff: its group, slot, extent base, n = L - 2 with the
            prompt-tail pair); the router allocates an extent of TP slices (pd_xfer.slice_bytes of the P pool's
            record geometry, x tp) in the arena of P's group's node (pd_roles.arena_of), FIFO: a request that does not
            fit waits (backpressure: P keeps it in its slot and prefills on), then ("pd_export", rid, extent) to P
  exported  P's ranks launched their slices' gathers and completed the request (slot freed, the prefix kept):
            ("pd_exported", [(rid, ok)]); plan 31: their helper threads may still be copying, so the request is
            WRITING (its extent cannot be freed) until every slice shows TAIL (`_when_written`, POLL_S polls; plan 37:
            a slice still without it WRITTEN_WAIT_S after the report stops the service); then the router sends
            ("pd_import", rid, ids, max_tokens, ignore_eos, handoff, extent) to D
  imported  D's decode-only admission seated it ("pd_seated") and its ranks imported their slices ("pd_imported");
            the extent is freed once every slice is DONE (pd_xfer.extent_quiet). D's first iteration verifies the
            prompt-tail pair (token 1) and D streams every token ("tok") to the frontend; D's finish frees its seat.
  cancel    while P holds it, to P; once the import was sent, to D (both acknowledge with "freed"); a request
            waiting for an extent leaves the queue; one cancelled while WRITING gets no import (its extent is freed
            once every slice shows TAIL). An extent is freed only when no rank will touch it again: every
            written slice complete (TAIL) and every read slice DONE. The frontend's request is released (its queue
            gets None) when both pools have let it go.
  early     a request that ends with its first token (max_tokens 1, EOS) ends on D's first iteration (D frees its
  finish    seat, its extent is already free); a one-token prompt's first token is P's prefill head output ("tok"
            from P): P frees it on a finish, else it is handed off with n_out 1.

Startup: when both pools are ready the router runs the P->D self-test (selftest_pd) through this path before the
service is ready.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import os
import threading
import time

from . import pd_roles, pd_xfer, selftest, selftest_pd
from . import settings as S
from .pd_handoff import ExtentAllocator, node_cpus, numa_pages, prefault
from .pd_sched import Handoff

log = logging.getLogger("merlin.serving.glm5_flash.service")
POLL_S = 0.002  # extents waiting for their last counters (a rank behind its leader by one event batch)
# plan 37: the longest a reported export may lack TAIL before the router stops the service (`_when_written`): 3 x the
# prefill rank's own limit, whose error can take 2 x (the age check, then a `_join` blocked at the cap): it comes first
WRITTEN_WAIT_S = float(os.environ.get("GLM_PD_WRITTEN_WAIT_S", 3 * pd_xfer.IMPORT_WAIT_S))
STUB_ARENA_MB = 64
DEVICE_ARENA_GB = 32  # per NUMA node: 18 mean (131k-token) records of 1.86 GB, or two 1M ones of 13.8 GB


class PDReq:
    __slots__ = ("rid", "ids", "max_tokens", "ignore_eos", "safe", "salt", "p", "d", "h", "ext", "export_sent",
                 "seated", "cancelling", "selftest", "tokens", "t0", "t_ready", "t_export", "t_imported", "d_group",
                 "finished", "place", "writing")

    def __init__(self, rid, ids, max_tokens, ignore_eos, safe, salt, selftest_=False, place=None):
        self.rid, self.ids, self.max_tokens, self.ignore_eos = rid, ids, max_tokens, ignore_eos
        self.safe, self.salt = safe, salt
        self.place = place  # (debug, GLM_DEBUG_PLACE: [prefill DP group, decode DP group]; None: the router's choice)
        self.p = "prefill"  # prefill -> ready -> exporting -> done (exported, finished or cancelled on P)
        self.d = None  # None (never sent) -> queued -> seated -> running -> done (finished or cancelled on D)
        self.h: Handoff | None = None
        self.ext: pd_xfer.Extent | None = None
        self.export_sent = self.seated = self.cancelling = self.finished = False
        self.writing = False  # plan 31: P reported it exported, its slices are not all TAIL yet (no import, no free)
        self.selftest = selftest_
        self.tokens: list = []
        self.t0 = time.monotonic()
        self.t_ready = self.t_export = self.t_imported = None
        self.d_group = None


def _pcts(xs) -> dict:
    s = sorted(xs)
    return dict(n=len(s), p50=s[len(s) // 2], p90=s[min(len(s) - 1, int(0.9 * len(s)))], max=s[-1]) if s else {}


class PDRouter:
    """svc: the frontend Service (its rids, prof, ready, stop, mark_ready and the on_tokens / on_cached / on_released
    callbacks); `pools(Replica)` makes its two pools (the frontend's replicas)."""

    def __init__(self, svc, world: int, tp: int, stub: bool):
        self.svc, self.P, self.D = svc, None, None
        self.world, self.tp, self.stub = world, tp, stub
        n = 2 if pd_roles.table_applies(world, tp) else 1  # one arena per NUMA node on the device's layout
        size = (int(float(os.environ.get("GLM_PD_ARENA_MB", STUB_ARENA_MB)) * 2 ** 20) if stub else
                int(float(os.environ.get("GLM_PD_ARENA_GB", DEVICE_ARENA_GB)) * 2 ** 30))
        self.arenas = [pd_xfer.Arena.create(size, f"glm_pd_arena{k}") for k in range(n)]
        self.allocs = [ExtentAllocator(a.size) for a in self.arenas]
        self.placed = None  # (on the device) the arenas' prefault: first touch from each node's CPUs, joined before ready
        self.reqs: dict[int, PDReq] = {}
        self.backlog = [collections.deque() for _ in self.arenas]  # per arena: prefilled requests waiting (FIFO)
        self.pending: set[int] = set()  # rids whose extent waits for its counters (`_poll`)
        self.geom = None
        self.poller = None
        self.closed = False  # (close(): no arena access after it, a poll already scheduled included)
        self.st = None  # the self-test's request (PDReq) while it runs
        self.st_result = None
        self.counters = collections.Counter()
        self.samples = {k: collections.deque(maxlen=4096) for k in ("ready_to_import_ms", "export_ms", "written_ms",
                                                                     "backlog_ms")}

    # ------------------------------------------------------------------ spawn plumbing
    def pools(self, replica_cls) -> list:
        """The deployment's pools as frontend Replicas: pool k = settings.PD_ROLES[k] runs Profile.pd[k] on
        pd_roles.pool_cores, every rank with the hand-off arenas (inherited fds) and its role."""
        out = []
        profs = [S.PROFILES[name] for name in self.svc.prof.pd]
        table = None if self.stub or not any(p.numa_place for p in profs) else pd_roles.core_table_or_none(log.info)
        for k, (role, prof) in enumerate(zip(S.PD_ROLES, profs)):
            env = {S.PROFILE_ENV: prof.name, pd_roles.ROLE_ENV: role,
                   pd_xfer.ARENAS_ENV: pd_xfer.arenas_env(self.arenas)}
            cores = pd_roles.pool_cores(k, role, self.world, self.tp)
            out.append(replica_cls(self.svc, k, self.world, pd=dict(
                role=role, profile=prof.name, cores=cores, env=env, fds=tuple(a.fd for a in self.arenas),
                stub=self.stub, place={c: pd_roles.placement_env(c, prof, table, self.stub) for c in cores})))
        self.P, self.D = out
        if not self.stub and len(self.arenas) > 1:  # node k's arena: first-touched from node k's CPUs, while ranks load
            ex = set(pd_roles.parse_cpulist(profs[0].cpu_exclude))
            self.placed = threading.Thread(target=self._prefault, args=(ex,), name="pd-arena-prefault", daemon=True)
            self.placed.start()
        return out

    def _prefault(self, exclude: set) -> None:
        for k, a in enumerate(self.arenas):
            try:
                r = prefault(a, [c for c in node_cpus(k) if c not in exclude])
                log.info("P/D arena %d (node %d): %.1f GiB prefaulted %s, pages per node %s", k, k, a.size / 2 ** 30,
                         r, numa_pages(a))
            except OSError as e:  # (an optimization: the copies fault the pages in instead)
                log.warning("P/D arena %d prefault failed: %s", k, e)

    def close(self) -> None:
        self.closed = True
        if self.poller is not None:
            self.poller.cancel()
            self.poller = None
        for a in self.arenas:
            try:
                a.close()
            except (BufferError, OSError):
                pass

    # ------------------------------------------------------------------ readiness and the self-test
    def on_ready(self, rep, info: dict) -> None:
        """A pool is warm: check what it reports; both warm: the P->D self-test (then svc.mark_ready())."""
        pd = info.get("pd") or {}
        want = "prefill" if rep is self.P else "decode"
        try:
            if pd.get("role") != want:
                raise ValueError(f"reported P/D role {pd.get('role')!r}, expected {want!r}")
            if pd.get("tp") != self.tp or pd.get("world") != self.world:
                raise ValueError(f"tp {pd.get('tp')} / world {pd.get('world')} != the deployment's {self.tp} / "
                                 f"{self.world} (the hand-off goes TP rank t -> TP rank t)")
            if rep is self.P:
                self.geom = pd.get("geometry")
                pd_xfer.slice_bytes(self.geom, 1)  # (raises for a geometry this runtime cannot move)
        except (ValueError, TypeError, KeyError) as e:
            from .frontend import EXIT_WARMUP_FAILED

            return self.svc.stop(EXIT_WARMUP_FAILED, f"pool {rep.index} ({want}): {e}")
        if self.P.ready and self.D.ready and self.st is None:
            if (self.P.info.get("pd") or {}).get("mtp_k") != (self.D.info.get("pd") or {}).get("mtp_k"):
                from .frontend import EXIT_WARMUP_FAILED

                return self.svc.stop(EXIT_WARMUP_FAILED, "the pools run different MTP k (the prompt-tail pair rule)")
            self.start_selftest()

    def start_selftest(self) -> None:
        """Both pools are ready: the P->D self-test (selftest_pd), then svc.mark_ready()."""
        if self.placed is not None:
            self.placed.join()  # (the prefault ran while the pools loaded)
        ids = selftest_pd.prompt()
        rid = next(self.svc.rids)
        R = PDReq(rid, ids, selftest_pd.SELFTEST_NEW_TOKENS, True, None, "glm-pd-selftest", selftest_=True)
        self.st = R
        self._arrive(R)
        log.info("P/D self-test: request %d, %d prompt tokens, %d new tokens", rid, len(ids), R.max_tokens)
        loop = asyncio.get_running_loop()
        loop.call_later(selftest_pd.SELFTEST_TIMEOUT_S, self._selftest_timeout, R)

    def _selftest_timeout(self, R: PDReq) -> None:
        if self.st is R and self.st_result is None:
            self._selftest_fail("timeout", f"no result after {selftest_pd.SELFTEST_TIMEOUT_S:.0f} s (P {R.p}, D {R.d}, "
                                           f"{len(R.tokens)} tokens)")

    def _selftest_fail(self, kind: str, why: str) -> None:
        code = selftest.exit_code(selftest_pd.TEST, kind)
        self.st_result = dict(ok=False, kind=kind, why=why)
        self.svc.stop(code, f"P->D self-test {kind} (exit {code}): {why}")

    def _selftest_done(self, R: PDReq) -> None:
        want = selftest_pd.reference(R.ids, R.max_tokens, self.stub)
        got = [t for t, _ in R.tokens]
        secs = round(time.monotonic() - R.t0, 2)
        if want is not None and got != want:
            return self._selftest_fail("fail", f"tokens {got} != the colocated {want}")
        self.st_result = dict(ok=True, tokens=got, reference=want is not None, seconds=secs, group=R.d_group,
                              cached=R.h.cached if R.h else None)
        log.info("P/D self-test PASS in %.1f s: %s", secs, self.st_result)
        self.svc.mark_ready()

    # ------------------------------------------------------------------ the frontend's side
    def submit(self, rid: int, ids, max_tokens: int, ignore_eos: bool, safe=None, salt=None, place=None) -> None:
        self._arrive(PDReq(rid, ids, max_tokens, ignore_eos, safe, salt, place=place))

    def _arrive(self, R: PDReq) -> None:
        self.reqs[R.rid] = R
        self.counters["requests"] += 1
        self.P.send(("add", R.rid, R.ids, R.max_tokens, R.ignore_eos, R.safe, R.salt)
                    + ((R.place[0],) if R.place is not None else ()))

    def cancel(self, rid: int) -> None:
        R = self.reqs.get(rid)
        if R is None or R.cancelling or R.finished:
            return
        R.cancelling = True
        self.counters["cancels"] += 1
        for bl in self.backlog:
            if R in bl:
                bl.remove(R)
        if R.p != "done":
            self.P.send(("cancel", rid))
        if R.d not in (None, "done"):
            self.D.send(("cancel", rid))
        self._settle(R)

    # ------------------------------------------------------------------ the pools' side
    def on_message(self, rep, msg) -> bool:
        """A pool leader's message; False: not the router's (the frontend handles it: warm / ready / stats / error)."""
        kind = msg[0]
        h = getattr(self, f"_{'p' if rep is self.P else 'd'}_{kind}", None)
        if h is None:
            return False
        h(msg[1])
        return True

    def _p_cached(self, items) -> None:
        for rid, n, *g in items:
            R = self.reqs.get(rid)
            if R is not None and not R.selftest:
                self.svc.on_cached(rid, n, g[0] if g else None)

    def _d_cached(self, items) -> None:  # (the decode pool admits no prompt: nothing to report)
        pass

    def _p_pd_ready(self, items) -> None:
        now = time.monotonic()
        for t in items:
            h = Handoff(*t)
            R = self.reqs.get(h.rid)
            if R is None or R.p != "prefill":
                continue
            R.h, R.p, R.t_ready = h, "ready", now
            if not R.cancelling:
                self._try_export(R)

    def _p_pd_exported(self, items) -> None:
        now = time.monotonic()
        for rid, ok in items:
            R = self.reqs.get(rid)
            if R is None:
                continue
            R.p = "done"
            self.counters["exports"] += 1
            if R.t_export is not None:
                self.samples["export_ms"].append(1e3 * (now - R.t_export))
            if not ok or R.cancelling:
                self._settle(R)
                continue
            R.writing = True  # plan 31: the copies may still land; import (or free) once every slice shows TAIL
            self._when_written(R, lambda R=R: self._written(R))

    def _written(self, R: PDReq) -> None:
        """Plan 31: every slice of R's record shows TAIL: the import (none when cancelled meanwhile: its extent is
        freed now that no rank writes it)."""
        R.writing = False
        if R.t_export is not None:
            self.samples["written_ms"].append(1e3 * (time.monotonic() - R.t_export))
        if R.cancelling:
            return self._settle(R)
        spec = selftest_pd.corrupt_spec(self.stub) if R.selftest else None
        if spec is not None:  # TEST-ONLY: flip one byte of the record (every slice is complete)
            return self._corrupt_then_import(R, spec)
        self._import(R)

    def _import(self, R: PDReq) -> None:
        R.d = "queued"
        self.D.send(("pd_import", R.rid, R.ids, R.max_tokens, R.ignore_eos, tuple(R.h),
                     R.ext.to_dict(digest=R.selftest)) + ((R.place[1],) if R.place is not None else ()))

    def _when_written(self, R: PDReq, fn, t0: float | None = None) -> None:
        """fn() once every slice of R's record shows TAIL (POLL_S polls from t0, the first). Plan 37: a slice still
        without it WRITTEN_WAIT_S later stops the service (fails closed; fn never runs): a copy that hangs blocks its
        prefill rank's in-order helper, so that group's later exports would hang too."""
        if self.closed or R.ext is None:
            return
        a, now = self.arenas[R.ext.arena], time.monotonic()
        if pd_xfer.extent_written(a, R.ext, R.rid):
            return fn()
        t0 = now if t0 is None else t0
        if now - t0 > WRITTEN_WAIT_S:
            from .frontend import EXIT_RANK_DIED, EXIT_WARMUP_FAILED

            late = [t for t in range(R.ext.ranks) if a.get(R.ext.slice_off(t) + pd_xfer.H_RID) != R.rid
                    or a.get(R.ext.slice_off(t) + pd_xfer.C_TAIL) != 1]
            self.counters["written_timeouts"] += 1
            return self.svc.stop(EXIT_RANK_DIED if self.svc.ready else EXIT_WARMUP_FAILED,
                                 f"P/D export of request {R.rid}: slice(s) {late} of its extent show no TAIL "
                                 f"{now - t0:.0f} s after its prefill pool reported it exported (WRITTEN_WAIT_S "
                                 f"{WRITTEN_WAIT_S:.0f} s): its import is never sent")
        asyncio.get_running_loop().call_later(POLL_S, self._when_written, R, fn, t0)

    def _corrupt_then_import(self, R: PDReq, spec) -> None:
        t, b = spec
        a = self.arenas[R.ext.arena]
        off = R.ext.slice_off(t) + pd_xfer.HEADER + b
        a.bytes_view(off, 1)[0] ^= 0x01
        log.warning("TEST-ONLY %s: flipped bit 0 of byte %d of slice %d of the self-test's record",
                    selftest_pd.CORRUPT_ENV, b, t)
        self._import(R)

    def _p_tok(self, items) -> None:  # a one-token prompt's first token (P's prefill head)
        self._tokens(items, "p")

    def _d_tok(self, items) -> None:
        self._tokens(items, "d")

    def _tokens(self, items, side: str) -> None:
        out, ended = [], []
        for rid, tok, fin in items:
            R = self.reqs.get(rid)
            if R is None:
                continue
            if fin is not None:
                R.finished = True
                if side == "p":
                    R.p = "done"
                else:
                    R.d = "done"
                    if len(R.tokens) == 0:
                        self.counters["early_finish"] += 1
            if R.selftest:
                R.tokens.append((tok, fin))
                if fin is not None:
                    self._selftest_done(R)
            else:
                out.append((rid, tok, fin))
                R.tokens.append(None)  # (counted only)
            if fin is not None:
                ended.append(R)
        if out:
            self.svc.on_tokens(out)  # (before any release: the frontend drops a released request's tokens)
        for R in ended:
            self._settle(R)

    def _p_freed(self, items) -> None:
        for rid in items:
            R = self.reqs.get(rid)
            if R is not None and R.p != "done":
                R.p = "done"
                self._settle(R)

    def _d_freed(self, items) -> None:
        for rid in items:
            R = self.reqs.get(rid)
            if R is not None and R.d not in (None, "done"):
                R.d = "done"
                self._settle(R)

    def _d_pd_seated(self, items) -> None:
        for rid, g in items:
            R = self.reqs.get(rid)
            if R is not None:
                R.seated, R.d_group = True, g
                if R.d == "queued":
                    R.d = "seated"
                if not R.selftest:
                    self.svc.on_seated(rid, g)

    def _d_pd_imported(self, items) -> None:
        now = time.monotonic()
        for rid in items:
            R = self.reqs.get(rid)
            if R is None:
                continue
            if R.d in ("queued", "seated"):
                R.d = "running"
            R.t_imported = now
            self.counters["imports"] += 1
            if R.t_ready is not None:
                self.samples["ready_to_import_ms"].append(1e3 * (now - R.t_ready))
            self._settle(R)

    # ------------------------------------------------------------------ extents
    def _try_export(self, R: PDReq) -> bool:
        if R.p != "ready" or R.cancelling or R.ext is not None:
            return False
        k = pd_roles.arena_of(R.h.group, self.world, self.tp) % len(self.arenas)  # its prefill group's node's
        bl = self.backlog[k]
        if bl and bl[0] is not R:
            self._wait(R, bl)  # FIFO: an earlier request waits for an extent of this arena
            return False
        sb = pd_xfer.slice_bytes(self.geom, R.h.n)
        if sb * self.tp > self.allocs[k].capacity * self.allocs[k].unit:
            from .frontend import EXIT_RANK_DIED, EXIT_WARMUP_FAILED

            self.svc.stop(EXIT_RANK_DIED if self.svc.ready else EXIT_WARMUP_FAILED,
                          f"request {R.rid}'s hand-off record ({R.h.n} positions: {sb * self.tp} B) exceeds the "
                          f"{self.arenas[k].size} B hand-off arena")
            return False
        off = self.allocs[k].alloc(sb * self.tp)
        if off is None:
            self._wait(R, bl)  # backpressure: the request keeps its prefill slot meanwhile
            return False
        if bl and bl[0] is R:
            bl.popleft()
            self.samples["backlog_ms"].append(1e3 * (time.monotonic() - R.t_export))
        R.ext = pd_xfer.Extent(k, off, sb, self.tp)
        R.p, R.export_sent, R.t_export = "exporting", True, time.monotonic()
        self.P.send(("pd_export", R.rid, R.ext.to_dict(digest=R.selftest)))
        return True

    def _wait(self, R: PDReq, bl) -> None:
        if R not in bl:
            bl.append(R)
            R.t_export = time.monotonic()
            self.counters["backpressure"] += 1

    def _releasable(self, R: PDReq) -> bool:
        """No rank will start touching R's extent any more (its last accesses may still be landing: `_quiet`)."""
        if R.writing:  # plan 31: between P's report and TAIL (the import, or a cancel's free, follows)
            return False
        if R.d is None:  # never sent to D: free once P is done with it (its export, if any, completes on P)
            return R.p == "done" or (R.cancelling and not R.export_sent)
        return R.d in ("running", "done")

    def _settle(self, R: PDReq) -> None:
        if R.ext is not None and self._releasable(R):
            a = self.arenas[R.ext.arena]
            if pd_xfer.extent_quiet(a, R.ext, R.rid, R.export_sent, R.seated):
                self._free(R)
            else:
                self.pending.add(R.rid)
                if self.poller is None:
                    self.poller = asyncio.get_running_loop().call_later(POLL_S, self._poll)
        if R.ext is None and R.p == "done" and R.d in (None, "done") and self.reqs.get(R.rid) is R:
            del self.reqs[R.rid]
            self.pending.discard(R.rid)
            if not R.selftest:
                self.svc.on_released(R.rid, finished=R.finished)

    def _poll(self) -> None:
        self.poller = None
        if self.closed:
            return
        for rid in list(self.pending):
            R = self.reqs.get(rid)
            self.pending.discard(rid)
            if R is not None:
                self._settle(R)

    def _free(self, R: PDReq) -> None:
        k = R.ext.arena
        self.allocs[k].free(R.ext.offset)
        R.ext = None
        self.pending.discard(R.rid)
        bl = self.backlog[k]
        while bl:
            head = bl[0]
            if head.cancelling or head.p != "ready" or head.ext is not None:
                bl.popleft()
                continue
            if not self._try_export(head):
                break

    # ------------------------------------------------------------------ reports
    def stats(self) -> dict:
        states = collections.Counter(f"{R.p}/{R.d}" for R in self.reqs.values())
        return dict(counters=dict(self.counters), inflight=len(self.reqs), backlog=[len(b) for b in self.backlog],
                    states=dict(states), arenas=[dict(capacity=al.capacity * al.unit, free=al.free_bytes(),
                                                      largest_free=max((n for _, n in al.runs()), default=0))
                                                 for al in self.allocs],
                    latency_ms={k: _pcts(list(v)) for k, v in self.samples.items()}, selftest=self.st_result)

    def config(self) -> dict:
        P, D = (S.PROFILES[n] for n in self.svc.prof.pd)
        return dict(pools=[dict(role="prefill", profile=P.name, cores=self.P.cores),
                           dict(role="decode", profile=D.name, cores=self.D.cores)],
                    pairing="prefill TP rank t of group g -> decode TP rank t of the decode group the decode-only "
                            "admission picks (least loaded, the same NUMA node on a tie); pd_roles.PD_CHIPS",
                    arenas=[a.size for a in self.arenas])
