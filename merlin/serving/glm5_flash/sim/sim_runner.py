"""Virtual-clock simulator runner driving GLM-5.3-Flash's *real* `ReplicaScheduler`.

Executes GLM-5.3-Flash's actual production `ReplicaScheduler`, `PrefixCache` (including
page-aligned KDA snapshots and host-DRAM spill/fill tier), cross-group prefill coalescing,
decode-priority deferral, strict warmed-shape checks, and MTP `SynAccept` error diffusion on
pure CPU against `Glm5CostModel`. Supports both multi-replica (`replicas=2`, 16-chip
`trn2.48xlarge`) and single-chip (`TRN2_1CHIP`, `replicas=1`) topologies.

Zero PyTorch or Neuron SDK imports required.
"""

from __future__ import annotations

import dataclasses
import random
import statistics
from dataclasses import dataclass, field
from typing import Any

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.scheduler import HOST_COPY_KINDS, Plan, ReplicaScheduler
from merlin.sim.runner import ReplaySummary, VirtualClock
from merlin.sim.schema import StepCost, StepCostModel, StepSummary

from .cost_model import Glm5CostConfig, Glm5CostModel


def host_unit_bytes(tp: int = 8, mtp_k: int = 3) -> tuple[int, int]:
    """Per-rank host-tier accounting bytes `(page_bytes, snap_bytes)` matching `Engine.host_unit_bytes`.

    - One physical arena page (2048 tokens) across 11 DSA layers (+1 MTP layer when `mtp_k > 0`):
      latent (576 bf16) + pooled keys (128 fp32 per 4 tokens) ≈ 26.8-30.0 MiB/rank.
    - One KDA snapshot across 34 KDA layers at `Hl = 64 // tp` heads/rank:
      conv `[3, 3*Hl*128]` bf16 + ssm `[Hl, 128, 128]` fp32 ≈ 18.45 MB/rank at `tp=8`.
    """
    n_dsa = 12 if mtp_k else 11
    page_tokens = 2048
    page_bytes = n_dsa * (2 * 576 * page_tokens + 4 * 128 * (page_tokens // 4))
    hl = max(1, 64 // max(1, tp))
    snap_bytes = 34 * (3 * 3 * hl * 128 * 2 + hl * 128 * 128 * 4)
    return page_bytes, snap_bytes


def summarize_plan(
    plan: Plan,
    *,
    dp: int,
    mtp_k: int = 0,
    pipelined: bool = False,
) -> StepSummary:
    """Convert a real GLM-5.3-Flash `Plan` into a `merlin.sim.StepSummary`."""
    shape = plan.shape
    fills = 0
    spills = 0
    snap_ops = 0
    dev_snap_ops = 0  # device KDA "snap" (slot -> snapshot) and "restore" (snapshot -> slot) ops
    d2d_copy_pages = 0
    xmove_pages = 0
    xmove_snaps = 0
    if plan.ops:
        for gops in plan.ops:
            for op in gops:
                kind = op[0]
                if kind == "fill":
                    fills += len(op[3])
                elif kind == "spill":
                    spills += len(op[3])
                elif kind in ("fill_snap", "spill_snap"):
                    snap_ops += 1
                elif kind in ("snap", "restore"):
                    dev_snap_ops += 1
                elif kind == "copy":
                    d2d_copy_pages += len(op[1])
                elif kind == "xexport":  # issue 19: priced once per migrated page (export + import)
                    xmove_pages += len(op[3])
                elif kind == "xexport_snap":
                    xmove_snaps += 1

    if plan.kind == "prefill":
        act = [it for it in plan.items if it is not None]
        prefill_tokens = sum(len(it.ids) for it in act)
        max_chunk = max((len(it.ids) for it in act), default=0)
        ends = [it.start + len(it.ids) for it in act]
        max_ctx = max(ends) if ends else int(shape[2])
        mean_ctx = int(sum(ends) / len(ends)) if ends else int(shape[2])
        return StepSummary(
            step_kind="prefill",
            groups_total=dp,
            groups_busy=max(1, len(act)),
            is_sp=False,
            prefill_tokens=prefill_tokens,
            prefill_chunk=max_chunk,
            max_context=max_ctx,
            mean_context=mean_ctx,
            host_kv_fills=fills,
            host_kv_spills=spills,
            extra={
                "shape_t": int(shape[1]),
                "shape_c": int(shape[2]),
                "host_snap_ops": snap_ops,
                "dev_snap_ops": dev_snap_ops,
                "d2d_copy_pages": d2d_copy_pages,
                "xmove_pages": xmove_pages,
                "xmove_snaps": xmove_snaps,
            },
        )

    if plan.kind == "spec":
        live_seqs = [s for row in plan.seqs for s in row if s is not None]
        n_blocks = len(live_seqs)
        n_rows = n_blocks * (mtp_k + 1)
        ctxs = [len(s.prompt) + s.n_out for s in live_seqs]
        max_ctx = max(ctxs) if ctxs else int(shape[2])
        mean_ctx = int(sum(ctxs) / len(ctxs)) if ctxs else int(shape[2])
        solo = len(shape) > 3 and shape[3] == "solo"
        return StepSummary(
            step_kind="verify",
            groups_total=dp,
            groups_busy=max(1, sum(1 for row in plan.seqs if any(s is not None for s in row))),
            decode_rows=n_rows,
            decode_seqs=n_blocks,
            verify_blocks=n_blocks,
            draft_tokens=mtp_k,
            max_context=max_ctx,
            mean_context=mean_ctx,
            host_kv_fills=fills,
            host_kv_spills=spills,
            extra={
                "shape_b": int(shape[1]),
                "shape_c": int(shape[2]),
                "solo": solo,
                "pipelined": pipelined,
                "host_snap_ops": snap_ops,
                "dev_snap_ops": dev_snap_ops,
                "d2d_copy_pages": d2d_copy_pages,
                "xmove_pages": xmove_pages,
                "xmove_snaps": xmove_snaps,
            },
        )

    # Plain decode step
    live_rows = [r for grp in plan.items for r in grp]
    ctxs = [r.pos + 1 for r in live_rows]
    max_ctx = max(ctxs) if ctxs else int(shape[2])
    mean_ctx = int(sum(ctxs) / len(ctxs)) if ctxs else int(shape[2])
    return StepSummary(
        step_kind="decode",
        groups_total=dp,
        groups_busy=max(1, sum(1 for grp in plan.items if grp)),
        decode_rows=len(live_rows),
        decode_seqs=len(live_rows),
        max_context=max_ctx,
        mean_context=mean_ctx,
        host_kv_fills=fills,
        host_kv_spills=spills,
        extra={
            "shape_b": int(shape[1]),
            "shape_c": int(shape[2]),
            "pipelined": pipelined,
            "host_snap_ops": snap_ops,
            "dev_snap_ops": dev_snap_ops,
            "d2d_copy_pages": d2d_copy_pages,
            "xmove_pages": xmove_pages,
            "xmove_snaps": xmove_snaps,
        },
    )


def cold_ttft_s(
    prof: S.Profile,
    cost_model: StepCostModel,
    prompt_len: int,
    *,
    mtp_k: int | None = None,
    seed: int = 1,
) -> tuple[float, int]:
    """One cold request of `prompt_len` random tokens alone on fresh replicas: its time to first token on the virtual
    clock (s; steps only, no host / HTTP time outside them) and the prefill steps it took."""
    runner = Glm5SimRunner(prof, cost_model=cost_model, mtp_k=mtp_k)
    rng = random.Random(seed)
    ids = [7] + [rng.randrange(100, 150_000) for _ in range(prompt_len - 1)]
    rep = runner.replicas[runner.submit(1, ids, 1, arrive_s=0.0, safe=prompt_len - 64, session_id=1)]
    while 1 not in runner._first_tok_s and not rep.sched.idle():
        runner.step_replica(rep)
    return runner._first_tok_s[1], runner.prefill_steps


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (k - lo) * (xs[hi] - xs[lo])


@dataclass
class _ReplicaState:
    replica_id: int
    sched: ReplicaScheduler
    clock: VirtualClock = field(default_factory=VirtualClock)
    held: list[tuple[Any, ...]] = field(default_factory=list)
    held_since_s: float | None = None
    last_add_s: float | None = None
    idle_since_s: float = 0.0
    expect: int = 0
    last_step_kind: str | None = None
    active_rids: set[int] = field(default_factory=set)

    @property
    def load(self) -> int:
        return len(self.active_rids) + len(self.held)


class _StickyWaitRecorder:
    """Issue 19: wraps a replica's `PrefixCache.admit` to time, on the replica's virtual clock, how long each request
    waits for its own (sticky) DP group, and how much of that wait another group of the same replica had a free request
    slot and arena room for it (the time cross-group prefix migration, `xmove`, could recover). The admission decisions
    themselves are unchanged (the wrapper only reads `ok` and the cache's pure `_fit_evicting`)."""

    def __init__(self, state: "_ReplicaState") -> None:
        self.state = state
        cache = state.sched.cache
        self._admit = cache.admit
        self.cache = cache
        self.open: dict[int, list] = {}  # rid -> [t_first, t_last, other_group_free_at_t_last, free_s]
        self.waited_reqs = 0
        self.wait_s = 0.0
        self.free_s = 0.0
        cache.admit = self.admit

    def _other_free(self, wait_g: int, need: int, ok) -> bool:
        for g in range(self.cache.dp):
            if g != wait_g and ok(g) and self.cache._fit_evicting(g, need)[0] is not None:
                return True
        return False

    def admit(self, rid, prompt, salt, pre, need, ok):
        now = self.state.clock.now_s
        d = self._admit(rid, prompt, salt, pre, need, ok)
        rec = self.open.get(rid)
        if rec is not None and rec[2]:
            rec[3] += now - rec[1]
        if d.kind == "wait" and d.group is not None:  # a sticky wait (a deep hit whose group is full)
            free = self._other_free(d.group, need, ok)
            if rec is None:
                self.open[rid] = [now, now, free, 0.0]
            else:
                rec[1], rec[2] = now, free
        elif rec is not None and d.kind == "wait":  # now no room anywhere: not a sticky wait with another group free
            rec[1], rec[2] = now, False
        elif rec is not None:  # admitted after waiting
            del self.open[rid]
            self.waited_reqs += 1
            self.wait_s += now - rec[0]
            self.free_s += rec[3]
        return d


# The prefix cache's host-tier hit rule, pinned to the replayed run (glm-agentx-uc-c32 plan 13, after calibration 007).
# `PrefixCache._place_host` is the only code the two rules differ in (plan 8's 34544d51 also gave `_evict` / `_spill` a
# `keep` argument whose default, None, is the code before it):
#   consume  before plan 8 (prefix_cache.py at 7205ebac and every earlier tree; the result head 629d74a9 = j74, main
#            51d52440 = j96): the hit forgets its host entry first, then drops the idle entries its extent needs, whose
#            spills may take the entry's bytes; the entry is gone (`_place_host`: `self._host_forget(h)`)
#   keep     plan 8 (34544d51, merged by integration B: B 0c843099 = j75, D1 4e5f1a40 = j95, E1 ff99c16f): the entry is
#            kept and refreshed to most recent, and the dropped entries' spills never drop it (a spill that fits only
#            without it is skipped: `h.used = self.tick`, `self._evict(o, keep=h)`)
# Integration B made "keep" PrefixCache's own rule, so a replay that ran the live method replayed every run before plan
# 8 with plan 8: on D1's tree, calibration 006's head replay of j74 read TTFT p50 10.06 s instead of 4.64 s, and
# calibration 007's main replay of j96 +4.4%. The sim binds the replayed run's rule on every host-tier cache it builds
# (`Glm5SimRunner(keep_host=...)`: False = consume, True = keep), whatever the live tree's `_place_host` does.
HOST_HIT_RULES = ("consume", "keep")


def pin_host_hit(cache, keep: bool) -> None:
    """Bind the host-tier hit rule `keep` (True: plan 8's "keep"; False: "consume", before plan 8) on this cache
    instance (module note above): `_place_host` as the rule's own commit wrote it, over the cache's primitives."""
    import inspect

    from merlin.serving.glm5_flash.service import prefix_cache as PC

    keep = bool(keep)
    if keep and "keep" not in inspect.signature(cache._evict).parameters:
        raise TypeError("host-hit rule 'keep' needs PrefixCache._evict(keep=...) (plan 8, 34544d51)")

    def _place_host(rid, prompt, salt, need, h, ok):
        g = h.group
        if not ok(g):
            return None
        base, drop = cache._fit_evicting(g, need)
        if base is None:
            return None
        if keep:  # 34544d51: kept, most recent; the drops' spills never drop it
            h.used = cache.tick
            for o in drop:
                cache._evict(o, keep=h)
        else:  # 7205ebac: consumed (first: the drops below spill and must not drop h); freed after fill_snap
            cache._host_forget(h)
            for o in drop:
                cache._evict(o)
        base = cache._fit(g, need)
        cache._take(g, base, base + need)
        e = cache._new_entry(g, base, need, prompt, salt, rid)
        r, n = h.valid, h.npages
        dst = [base // PC.PAGE + i for i in range(n)]
        cpg = cache.host_pages
        ops = [("fill", h.hid, c, tuple(dst[i:i + cpg])) for c, i in enumerate(range(0, n, cpg))]
        ops.append(("fill_snap", h.hid, None))
        cache.stats["hits"] += 1
        cache.stats["host_hits"] += 1
        cache.stats["host_tokens"] += r
        cache.stats["prompt_tokens"] += len(prompt)
        cache.stats["cached_tokens"] += r
        return PC.Decision("host", g, e, r, ops, None)

    cache._place_host = _place_host
    cache.keep_on_hit = keep
    cache.host_hit = HOST_HIT_RULES[keep]


def keep_on_host_hit(cache) -> None:
    """glm-agentx-uc-c32 plan 8 (keep-on-hit): `pin_host_hit(cache, True)`. (Before calibration 008's worker this was a
    wrapper that re-indexed the consumed entry after the live `_place_host`; it became a no-op once integration B
    merged plan 8 into PrefixCache, and the pinned rule is plan 8's own code.)"""
    pin_host_hit(cache, True)


class Glm5SimRunner:
    """Multi-replica virtual-clock driver around GLM-5.3-Flash's real `ReplicaScheduler`."""

    def __init__(
        self,
        prof: S.Profile,
        cost_model: StepCostModel | None = None,
        *,
        mtp_k: int | None = None,
        mtp_al: float | None = None,
        rows_per_group: int | None = None,
        c128_max_step_ms: float | None = None,
        strict_shapes: bool = True,
        wave_quiet_s: float = S.WAVE_QUIET_S,
        wave_cap_s: float = S.WAVE_CAP_S,
        xmove: bool = False,
        snap_align: int | None = None,
        keep_host: bool = False,
    ) -> None:
        """xmove (issue 19 option B, sim-only): the prefix cache migrates a sticky hit to another DP group with a free
        slot and room instead of waiting (`PrefixCache(xmove=True)`). snap_align: the prefix cache's snapshot alignment
        instead of the service's (`settings.prefix_config`: SNAP_ALIGN_DEFAULT 2048), for a run whose code set another
        (glm5-trn2 plan 12, j42: 64). keep_host: the replayed run's host-tier hit rule, bound on every host-tier cache
        (`pin_host_hit`): True = plan 8's keep-on-hit (integration B onwards: j75, j95), False = consume (before plan 8:
        j74, j96, every earlier run), whatever the live tree's PrefixCache does."""
        self.prof = prof
        # (a latency-layout profile's own MTP, Profile.mtp_k with decode_layout "l64", is not modelled: its decode is
        # priced as the "dp" plain step, like its plain decode)
        own = 0 if prof.decode_layout == "l64" else prof.mtp_k
        self.mtp_k = own if mtp_k is None else int(mtp_k)
        self.cost_model = cost_model or Glm5CostModel(Glm5CostConfig.from_profile(prof.name, mtp_k=self.mtp_k))
        self.chips = int(getattr(getattr(self.cost_model, "cfg", None), "chips", max(1, prof.replicas * prof.world // S.CORES_PER_CHIP)))
        self.wave_quiet_s = float(wave_quiet_s)
        self.wave_cap_s = float(wave_cap_s)

        ecfg = dataclasses.replace(S.engine_config(prof=prof), mtp_k=self.mtp_k)
        self.ecfg = ecfg
        self.warmed = S.warm_shapes(ecfg)

        if rows_per_group is not None:
            cap = int(rows_per_group)
        elif prof.rows_per_group is not None:
            cap = int(prof.rows_per_group)
        else:
            # R1 startup cap probe priced through the cost model (exact rule from settings.py).
            limit = float(S.C128_MAX_STEP_MS if c128_max_step_ms is None else c128_max_step_ms)
            probe_ms = self.probe_cap_step_ms()
            cap = S.ROW_CAPS[1] if probe_ms <= limit else S.ROW_CAPS[0]
        self.rows_per_group = cap

        if self.mtp_k > 0:
            al = float(S.MTP_AL_TABLE_DEFAULT[str(self.mtp_k)] if mtp_al is None else mtp_al)
            spec = {"mode": "synthetic", "al": al, "k": self.mtp_k}
        else:
            spec = None

        pcfg = S.prefix_config(ecfg, prof)
        if pcfg is not None and xmove:
            pcfg["xmove"] = True
        if pcfg is not None and snap_align:
            pcfg["align"] = int(snap_align)
        if pcfg is not None and pcfg.get("host_bytes"):
            pcfg["page_bytes"], pcfg["snap_bytes"] = host_unit_bytes(tp=ecfg.tp, mtp_k=self.mtp_k)
        coalesce = S.coalesce_config(prof)
        defer_steps = S.prefill_defer_steps(prof)
        wave_cap = prof.wave_capacity(ecfg.pgroups, cap)

        self.replicas: list[_ReplicaState] = []
        for r in range(prof.replicas):
            sched = ReplicaScheduler(
                ecfg,
                S.EOS_IDS,
                chunk=prof.chunk,
                max_rows=cap,
                warmed=self.warmed,
                strict=strict_shapes,
                wave_capacity=wave_cap,
                spec=spec,
                continuous=prof.continuous,
                prefix=pcfg,
                coalesce=coalesce,
                defer_steps=defer_steps,
            )
            self.replicas.append(_ReplicaState(replica_id=r, sched=sched))
            if sched.cache is not None:  # the replayed run's host-hit rule, not the live tree's
                pin_host_hit(sched.cache, keep_host)
        # Issue 19: sticky-wait accounting (prefix-cache profiles only)
        self._sticky = [_StickyWaitRecorder(r) for r in self.replicas if r.sched.cache is not None]
        self.dec_ctx: dict[int, list[float]] = {}  # verify / decode context bucket -> [steps, priced ms] (run_totals)

        # Per-request & aggregate metrics
        self._arrived_s: dict[int, float] = {}
        self._first_tok_s: dict[int, float] = {}
        self._last_tok_s: dict[int, float] = {}
        self._out_counts: dict[int, int] = {}
        self._cached_by_rid: dict[int, int] = {}
        self._ttfts_ms: list[float] = []
        self._itls_ms: list[float] = []
        self._tpots_ms: list[float] = []
        self._prompt_tokens = 0
        self._cached_tokens = 0
        self._output_tokens = 0
        self._completed = 0
        self._session_replica: dict[int, int] = {}

        # Step counters (summed across replicas so mean_decode_step_ms is exact)
        self.total_steps = 0
        self.prefill_steps = 0
        self.decode_steps = 0
        self.verify_steps = 0
        self.prefill_device_s = 0.0
        self.decode_device_s = 0.0
        self.host_gap_s = 0.0
        self.kv_transfer_s = 0.0
        self.prefill_tokens = 0
        self.host_kv_fills = 0
        self.host_kv_spills = 0
        self.breakdown_s: dict[str, float] = {}
        self.busy_by_row: dict[str, float] = {}  # busy seconds per step-table row ("prefill TxC", "verify xC")
        # calibration 006: per replica [prefill steps, prefill s, decode steps, decode s, prefill rows] (final_state replicas[])
        self.rep_busy: dict[int, list] = {}
        self.last_cost: StepCost | None = None
        self.last_summary: StepSummary | None = None

    def probe_cap_step_ms(self) -> float:
        """Price R1's startup cap-probe shape (`spec_32x9216` with MTP, else `decode_16x9216`)."""
        if self.mtp_k > 0:
            s = StepSummary(
                step_kind="verify",
                groups_total=self.ecfg.dp,
                groups_busy=self.ecfg.dp,
                decode_rows=self.ecfg.dp * 16 * (self.mtp_k + 1),
                decode_seqs=self.ecfg.dp * 16,
                verify_blocks=self.ecfg.dp * 16,
                draft_tokens=self.mtp_k,
                max_context=self.ecfg.cmax,
                mean_context=self.ecfg.cmax,
                extra={"shape_b": max(self.ecfg.spec_rows), "shape_c": self.ecfg.cmax, "pipelined": False},
            )
        else:
            s = StepSummary(
                step_kind="decode",
                groups_total=self.ecfg.dp,
                groups_busy=self.ecfg.dp,
                decode_rows=self.ecfg.dp * 16,
                decode_seqs=self.ecfg.dp * 16,
                max_context=self.ecfg.cmax,
                mean_context=self.ecfg.cmax,
                extra={"shape_b": 16, "shape_c": self.ecfg.cmax, "pipelined": False},
            )
        return self.cost_model.price_step(s).total_ms

    def route_targets(self) -> list:
        """The replicas a frontend routes new requests to (all of them; a P/D runner: its prefill pool)."""
        return self.replicas

    def choose_replica(self, *, session_id: int | None = None) -> _ReplicaState:
        """Frontend replica routing: session-sticky for cached AgentX turns, else least-loaded."""
        if session_id is not None and self.prof.continuous and session_id in self._session_replica:
            return self.replicas[self._session_replica[session_id]]
        chosen = min(self.replicas, key=lambda r: (r.load, r.clock.now_s, r.replica_id))
        if session_id is not None and self.prof.continuous:
            self._session_replica[session_id] = chosen.replica_id
        return chosen

    def submit(
        self,
        rid: int,
        prompt_ids: list[int],
        max_tokens: int,
        arrive_s: float,
        *,
        safe: int | None = None,
        salt: Any = None,
        session_id: int | None = None,
        replica: int | None = None,
    ) -> int:
        """Route an arriving request to a replica (or to `replica`, routed by the caller) and return its replica_id."""
        r = self.replicas[replica] if replica is not None else self.choose_replica(session_id=session_id)
        if r.sched.idle() and not r.held and arrive_s > r.clock.now_s:
            r.clock.advance_to(arrive_s)
        self._arrived_s[rid] = arrive_s
        self._prompt_tokens += len(prompt_ids)
        ev = ("add", rid, prompt_ids, max_tokens, True, safe, salt)
        if self.prof.continuous:
            r.active_rids.add(rid)
            r.sched.apply_events([ev])
            self._drain_admit_log(r)
        else:
            r.held.append(ev)
            if r.held_since_s is None:
                r.held_since_s = arrive_s
            r.last_add_s = arrive_s
            self._maybe_release_wave(r, now_s=arrive_s, force=False)
        return r.replica_id

    def _drain_admit_log(self, r: _ReplicaState) -> None:
        if r.sched.admit_log:
            for rid, cached, _grp in r.sched.admit_log:
                self._cached_by_rid[rid] = cached
            r.sched.admit_log.clear()

    def _maybe_release_wave(self, r: _ReplicaState, now_s: float, *, force: bool = False) -> bool:
        """Release held wave arrivals on an idle wave-mode replica (mirrors worker.Leader)."""
        if self.prof.continuous or not r.held or not r.sched.idle():
            return False
        cap = r.sched.wave_capacity()
        full = len(r.held) >= cap
        base_t = max(r.idle_since_s, r.last_add_s if r.last_add_s is not None else r.idle_since_s)
        cap_base_t = max(r.idle_since_s, r.held_since_s if r.held_since_s is not None else r.idle_since_s)
        quiet_ready = len(r.held) >= r.expect and now_s >= base_t + self.wave_quiet_s
        cap_ready = now_s >= cap_base_t + self.wave_cap_s
        if not (force or full or quiet_ready or cap_ready):
            return False
        if now_s > r.clock.now_s:
            r.clock.advance_to(now_s)
        batch = r.held
        r.held = []
        r.held_since_s = None
        r.last_add_s = None
        r.expect = min(len(batch), cap)
        for ev in batch:
            r.active_rids.add(ev[1])
        r.sched.apply_events(batch)
        self._drain_admit_log(r)
        return True

    def next_wave_release_s(self, r: _ReplicaState) -> float | None:
        if self.prof.continuous or not r.held or not r.sched.idle():
            return None
        if len(r.held) >= r.sched.wave_capacity():
            return max(r.clock.now_s, r.last_add_s or 0.0)
        base_t = max(r.idle_since_s, r.last_add_s if r.last_add_s is not None else r.idle_since_s)
        cap_base_t = max(r.idle_since_s, r.held_since_s if r.held_since_s is not None else r.idle_since_s)
        c_t = cap_base_t + self.wave_cap_s
        if len(r.held) >= r.expect:
            return max(r.clock.now_s, min(base_t + self.wave_quiet_s, c_t))
        return max(r.clock.now_s, c_t)

    def step_replica(self, r: _ReplicaState) -> list[int]:
        """Run one engine step on replica `r` and return the list of finished request IDs."""
        plan = r.sched.plan()
        if plan is None:
            return []

        has_host_copy = bool(
            plan.ops and any(op[0] in HOST_COPY_KINDS for gops in plan.ops for op in gops)
        )
        pipelined = (
            plan.kind in ("decode", "spec")
            and r.last_step_kind == plan.kind
            and not has_host_copy
        )
        summary = summarize_plan(plan, dp=self.ecfg.dp, mtp_k=self.mtp_k, pipelined=pipelined)
        cost = self.cost_model.price_step(summary)
        r.clock.advance_ms(cost.total_ms)
        r.last_step_kind = plan.kind
        rb = self.rep_busy.setdefault(r.replica_id, [0, 0.0, 0, 0.0, 0])
        i = 0 if summary.step_kind == "prefill" else 2
        rb[i] += 1
        rb[i + 1] += cost.total_ms / 1e3
        rb[4] += summary.prefill_tokens

        self.last_summary = summary
        self.last_cost = cost
        self.total_steps += 1
        if summary.step_kind == "prefill":
            self.prefill_steps += 1
            self.prefill_device_s += cost.device_ms / 1e3
            self.prefill_tokens += summary.prefill_tokens
        elif summary.step_kind == "verify":
            self.verify_steps += 1
            self.decode_device_s += cost.device_ms / 1e3
        else:
            self.decode_steps += 1
            self.decode_device_s += cost.device_ms / 1e3
        self.host_gap_s += cost.host_ms / 1e3
        self.kv_transfer_s += cost.kv_transfer_ms / 1e3
        self.host_kv_fills += summary.host_kv_fills
        self.host_kv_spills += summary.host_kv_spills
        for k, v in cost.breakdown.items():
            self.breakdown_s[k] = self.breakdown_s.get(k, 0.0) + v / 1e3
        extra = summary.extra or {}
        if summary.step_kind == "prefill":
            row = f"prefill {extra.get('shape_t') or summary.prefill_chunk}x{extra.get('shape_c') or summary.max_context}"
        else:
            row = f"{summary.step_kind} x{extra.get('shape_c') or summary.max_context}"
        self.busy_by_row[row] = self.busy_by_row.get(row, 0.0) + cost.total_ms / 1e3

        if plan.kind == "prefill":
            emitted = r.sched.apply_tokens(plan, [1009] * r.sched.dp)
        elif plan.kind == "spec":
            info = [
                [
                    (plan.spec["a_in"][g][i] if plan.spec["use"][g][i] else 0,) + (1009,) * (r.sched.k + 1)
                    for i in range(len(row))
                ]
                for g, row in enumerate(plan.seqs)
            ]
            emitted = r.sched.apply_spec(plan, info)
        else:
            ids = [[1009] * len(row) for row in plan.items]
            emitted = r.sched.apply_tokens(plan, ids)

        self._drain_admit_log(r)

        counts: dict[int, int] = {}
        finished: list[int] = []
        for rid, _tok, fin in emitted:
            counts[rid] = counts.get(rid, 0) + 1
            if fin is not None:
                finished.append(rid)

        now = r.clock.now_s
        for rid, cnt in counts.items():
            self._output_tokens += cnt
            prev_out = self._out_counts.get(rid, 0)
            self._out_counts[rid] = prev_out + cnt
            if rid not in self._first_tok_s:
                t0 = self._arrived_s.get(rid, now)
                self._ttfts_ms.append(max(0.0, (now - t0) * 1e3))
                self._first_tok_s[rid] = now
                self._cached_tokens += self._cached_by_rid.get(rid, 0)
                if cnt > 1:
                    per_tok = cost.total_ms / cnt
                    self._itls_ms.extend([per_tok] * (cnt - 1))
            else:
                dt_ms = max(0.0, (now - self._last_tok_s[rid]) * 1e3)
                per_tok = dt_ms / cnt
                self._itls_ms.extend([per_tok] * cnt)
            self._last_tok_s[rid] = now

        for rid in finished:
            r.active_rids.discard(rid)
            self._completed += 1
            n_out = self._out_counts.get(rid, 0)
            if n_out > 1 and rid in self._first_tok_s:
                tpot_ms = max(0.0, (now - self._first_tok_s[rid]) * 1e3) / (n_out - 1)
                self._tpots_ms.append(tpot_ms)

        if summary.step_kind != "prefill":  # the in-run decode table's analogue (a run's decode_ms_by_ctx)
            d = self.dec_ctx.setdefault(int(extra.get("shape_c") or summary.max_context), [0, 0.0])
            d[0] += 1
            d[1] += cost.total_ms

        if not self.prof.continuous and r.sched.idle():
            r.idle_since_s = r.clock.now_s
            if r.held:
                self._maybe_release_wave(r, now_s=r.clock.now_s, force=False)
        return finished

    def idle(self) -> bool:
        return all(r.sched.idle() and not r.held for r in self.replicas)

    def in_flight(self) -> set[int]:
        """Request ids submitted and not finished, over all replicas."""
        return {rid for r in self.replicas for rid in r.active_rids}

    def request_record(self, rid: int) -> dict[str, Any]:
        """One request's virtual-clock times (s; None before its first token) and its output token count."""
        return {
            "arrive_s": self._arrived_s.get(rid),
            "first_token_s": self._first_tok_s.get(rid),
            "last_token_s": self._last_tok_s.get(rid),
            "output_tokens": self._out_counts.get(rid, 0),
            "cached_tokens": self._cached_by_rid.get(rid, 0),
        }

    @property
    def wall_s(self) -> float:
        return max((r.clock.now_s for r in self.replicas), default=0.0)

    @property
    def tpot_ms_p50(self) -> float:
        return statistics.median(self._tpots_ms) if self._tpots_ms else 0.0

    @property
    def interactivity_tok_s_user(self) -> float:
        tpot = self.tpot_ms_p50 or (statistics.median(self._itls_ms) if self._itls_ms else 0.0)
        return (1000.0 / tpot) if tpot > 0 else 0.0

    def summary(self) -> ReplaySummary:
        return ReplaySummary(
            model_name=self.cost_model.name,
            chips=self.chips,
            wall_s=self.wall_s,
            total_steps=self.total_steps,
            prefill_steps=self.prefill_steps,
            decode_steps=self.decode_steps,
            verify_steps=self.verify_steps,
            prefill_device_s=self.prefill_device_s,
            decode_device_s=self.decode_device_s,
            host_gap_s=self.host_gap_s,
            kv_transfer_s=self.kv_transfer_s,
            prompt_tokens=self._prompt_tokens,
            cached_tokens=self._cached_tokens,
            prefill_tokens=self.prefill_tokens,
            output_tokens=self._output_tokens,
            completed_requests=self._completed,
            ttft_ms_p50=statistics.median(self._ttfts_ms) if self._ttfts_ms else 0.0,
            ttft_ms_p90=_percentile(self._ttfts_ms, 90.0),
            itl_ms_p50=statistics.median(self._itls_ms) if self._itls_ms else 0.0,
            itl_ms_p90=_percentile(self._itls_ms, 90.0),
            breakdown_s=dict(self.breakdown_s),
        )

    def scheduler_stats(self) -> dict[str, Any]:
        """Aggregated diagnostics across all replicas' real `ReplicaScheduler` instances."""
        unwarmed = sum(r.sched.stats.unwarmed_shapes for r in self.replicas)
        waves = sum(r.sched.stats.waves for r in self.replicas)
        held_iters = sum(r.sched.stats.held_iters for r in self.replicas)
        defer_steps = sum(r.sched.stats.defer_steps for r in self.replicas)
        spec_verify = sum(r.sched.stats.spec_verify_steps for r in self.replicas)
        spec_comm = sum(r.sched.stats.spec_committed_tokens for r in self.replicas)
        cache_hits = sum(r.sched.cache.stats["hits"] for r in self.replicas if r.sched.cache is not None)
        host_hits = sum(r.sched.cache.stats["host_hits"] for r in self.replicas if r.sched.cache is not None)
        host_spills = sum(r.sched.cache.stats["host_spills"] for r in self.replicas if r.sched.cache is not None)
        return {
            "replicas": len(self.replicas),
            "rows_per_group": self.rows_per_group,
            "mtp_k": self.mtp_k,
            "unwarmed_shapes": unwarmed,
            "waves": waves,
            "held_iters": held_iters,
            "defer_steps": defer_steps,
            "spec_al": round(spec_comm / spec_verify, 3) if spec_verify else 0.0,
            "tpot_ms_p50": round(self.tpot_ms_p50, 2),
            "interactivity_tok_s_user": round(self.interactivity_tok_s_user, 2),
            "cache_hits": cache_hits,
            "host_tier_hits": host_hits,
            "host_tier_spills": host_spills,
            "host_kv_fill_pages": self.host_kv_fills,
            "host_kv_spill_pages": self.host_kv_spills,
            **self.packing_stats(),
        }

    def packing_stats(self) -> dict[str, Any]:
        """Issue 19: DP prefill packing, as the service's /state reports it (`prefill_steps_by_groups`, real / shape
        rows), and the sticky-group queue wait per completed request (all of it, and the part during which another group
        of the same replica had a free slot and arena room)."""
        dp = self.ecfg.dp
        by_groups = [0] * dp
        real = shape = 0
        for r in self.replicas:
            st = r.sched.stats
            for i, n in enumerate(st.prefill_steps_by_groups or []):
                if i < dp:
                    by_groups[i] += n
            real += st.prefill_rows_real
            shape += st.prefill_rows_shape
        steps = sum(by_groups)
        done = max(1, self._completed)
        return {
            "prefill_steps_by_groups": by_groups,
            "prefill_groups_mean": round(sum((i + 1) * n for i, n in enumerate(by_groups)) / steps, 3) if steps else 0.0,
            "prefill_real_shape_pct": round(100.0 * real / shape, 1) if shape else 0.0,
            "sticky_wait_reqs": sum(x.waited_reqs for x in self._sticky),
            "sticky_wait_s_per_req": round(sum(x.wait_s for x in self._sticky) / done, 3),
            "sticky_wait_free_group_s_per_req": round(sum(x.free_s for x in self._sticky) / done, 3),
            "xmoves": sum(r.sched.cache.stats["xmoves"] for r in self.replicas if r.sched.cache is not None),
            "xmoved_pages": sum(r.sched.cache.stats["xmoved_pages"] for r in self.replicas if r.sched.cache is not None),
        }
