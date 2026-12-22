"""Prefill / decode disaggregation (P/D) for the GLM-5.3-Flash sim (glm-agentx-uc-c32 plan 13; the 8P:8D design of
roadmap-006 and plan 15), selected by the harness replay's deployment option (`agentx_harness`, `replay --deployment
pd`). Ported from the design planner's scratch prototype (planner-design work/pdsim.py, 2026-12-20): with
`PDConfig.proto()` the port reproduces its numbers bit for bit.

Deployment (16 chips): `p_replicas` prefill replicas of 8 chips (TP8 x DP4, the profile's engine) and one decode pool of 8
chips (`d_groups` DP groups), joined by a host-staged hand-off.
  prefill pool  the REAL `ReplicaScheduler` + `PrefixCache` (host tier, snapshots, sticky groups) of the profile with
                the pool's own settings (`p_arena_pages`, `p_host_gb`, `p_profile` overrides; coalescing off: nothing
                decodes there). Every request is submitted with max_tokens 1: the scheduler prefills prompt[:L-2] and
                the prompt-tail pair's spec iteration ends the request on the prefill pool. That iteration is priced at
                0 device ms (the prefill-only replica runs no verify; plan 12: "P samples nothing") plus the host-tier
                ops it carries, so a request leaves the pool right after its last chunk. A request whose whole output
                is y1 (the harness's primers and warm-up turns, max_tokens 1) ends there (y1 counted at that time).
  hand-off      bytes per rank = (prompt tokens x 13,056 B (12 DSA layers' latent + pooled keys) + the request's KDA
                state, 18,452,480 B per rank) / ... per rank of the TP8 group (`xfer`: full prompt | delta = the
                uncached suffix | zero); out at `out_bps_rank` (prefill clock), in at `in_bps_rank` (decode clock).
                block: both copies stall their pool (today's host-tier spill / fill ops); else they overlap and only
                delay the request (plan 12's streamed hand-off; `p_exposed_ms_per_page` / `d_exposed_ms_per_page` /
                `exposed_kda_ms` then price the device gathers / scatters that stay exposed, `stream` exports the
                cached prefix from admission so only the uncached tail is on the latency path).
  decode pool   continuous batching of imported requests (`DecodePool`, a model: the service has no decode-only
                scheduler yet; see the hook list in the plan 13 hand-off): a request takes the least-loaded group with a
                free seat (`d_seats` per group) and arena room (its context + output + 8 tokens of `d_arena_tokens`;
                an empty group takes any request). Lockstep MTP k = 3 iterations at the smallest context bucket of
                `d_spec_buckets` holding the deepest live request, the row bucket of `d_rows` that holds the fullest
                group (k + 1 rows per request). The synthetic acceptance (AL = the runner's MTP AL) is an error
                diffusion over the pool's verify steps, as `scheduler.SynAccept`. first_token "admit": y1 streams at
                admission (the prototype); "iter": the request's first iteration verifies its prompt-tail pair and
                commits y1 alone (plan 15's runtime), counted in the diffusion as a 1-token verify step.
  pricing       16-row iterations through the cost model's j7 verify (`Glm5CostModel._price_verify_j7`: the
                calibration's 16-row table, live-row credit, pipelined host gap). 24 / 32-row iterations: the cost
                model's row table when it has one (`verify_step_ms_override` rows with B != 16, e.g. a measured table,
                `measured_tables`), else the 16-row step at full width + `d32_scale` x the row delta of `d_row_model`:
                "i15" (the prototype's: the i15 formula's 32-row - 16-row step at the bucket; 24 rows: half of it) or
                "plan11" (plan 11's model: 0.75 ms per row + 1.40 us per row per 1,024 tokens of bucket past 32,768).
  idle          an idle decode pool waits for the next hand-off, bounded by the busy prefill replicas' clocks and the
                harness's next arrival (`arrival_hint`), at least 1 ms at a time (the prototype's quantum).
Accounting is the base runner's: TTFT from the arrival to y1, TPOT over the request's tokens after y1, tok/s/chip over
16 chips (`cost_model.cfg.chips`). Not modeled: the router's own latency, D-side prefix retention, the hand-off's host
DRAM, the prefill pool's HBM (its page / snapshot counts are inputs).
"""

from __future__ import annotations

import dataclasses
import heapq
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.scheduler import SchedStats
from merlin.sim.runner import VirtualClock
from merlin.sim.schema import StepCost, StepSummary

from .sim_runner import Glm5SimRunner, _percentile, summarize_plan

PAGE_TOKEN_BYTES = 26738688 / 2048  # 13,056 B per token per DP group: 12 DSA layers' latent + pooled keys (j31 log)
KDA_STATE_BYTES = 18452480 * 8  # one request's KDA state (34 layers' conv + fp32 ssm), all 8 ranks of its TP8 group
TP_RANKS = 8  # ranks of a TP8 group: the hand-off moves rank t -> rank t (plan 12)
D_ARENA_TOKENS = S.AGENTX_UC_ARENA_TOKENS * S.AGENTX_UC_ARENA_CP  # 90 physical pages per rank, CP-8: 1,474,560 / group
LADDER_131K = tuple(131072 * i for i in range(1, 9))  # plan 11's verify ladder: 131,072 .. 1,048,576 in 131,072 steps


@dataclass(frozen=True)
class PDConfig:
    """One P/D deployment (module docstring). The defaults are the prototype's (`proto()`)."""

    # prefill pool
    p_replicas: int = 1
    p_arena_pages: int | None = None  # physical arena pages per rank (None: the profile's, 90)
    p_host_gb: float = 16.0  # host tier GiB per rank (the node's 512 GiB over the pool's 32 ranks)
    p_profile: tuple = ()  # ((Profile field, value), ...) for the prefill replicas only
    p_pick: str = "rr"  # the prefill pick per DP group: "rr" (the scheduler's round robin) | "srf" (shortest remaining)
    # decode pool
    d_groups: int = 4
    d_seats: int = 8  # requests per DP group
    d_rows: tuple = (16, 32)  # verify row buckets per group (k + 1 rows per request)
    d_spec_buckets: tuple = tuple(S.AGENTX_UC_SPEC_BUCKETS)
    d_arena_tokens: int = D_ARENA_TOKENS  # logical tokens per DP group
    d_row_model: str = "i15"  # 24 / 32-row price without a row table: "i15" | "plan11"
    d32_scale: float = 1.0  # x that row delta
    first_token: str = "admit"  # "admit" | "iter"
    # hand-off
    xfer: str = "full"  # "full" | "delta" | "zero"
    block: bool = True
    out_bps_rank: float = 3.0e9  # cost_model host_kv_spill_ms_per_page (j6)
    in_bps_rank: float = 3.8e9  # host_kv_fill_ms_per_page (j6)
    stream: bool = False  # the cached prefix leaves the prefill pool from admission (plan 12): only the rest is latency
    p_exposed_ms_per_page: float = 0.0  # device gathers left on the prefill clock per physical page per rank (overlap)
    d_exposed_ms_per_page: float = 0.0  # device scatters left on the decode clock per physical page per rank
    exposed_kda_ms: float = 0.0  # the KDA state's gather (P) / scatter (D), each side
    p_exposed_kda_ms: float | None = None  # the prefill side's own KDA price (None: exposed_kda_ms)
    d_exposed_kda_ms: float | None = None  # the decode side's own (None: exposed_kda_ms)
    p_inflation: float = 0.0  # fractional step inflation of the copies running beside the pools' steps (overlap)
    d_inflation: float = 0.0

    @classmethod
    def proto(cls, **kw) -> "PDConfig":
        return cls(**kw)

    def with_overrides(self, overrides: dict[str, Any]) -> "PDConfig":
        kw: dict[str, Any] = {}
        for k, v in overrides.items():
            if k not in self.__dataclass_fields__:
                raise KeyError(f"Unknown PDConfig field {k!r}; valid: {sorted(self.__dataclass_fields__)}")
            cur = getattr(self, k)
            if k == "p_profile":
                kw[k] = tuple(sorted({**dict(cur), **dict(v)}.items())) if isinstance(v, (dict, tuple, list)) else v
            elif isinstance(cur, bool):
                kw[k] = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")
            elif isinstance(cur, tuple):
                kw[k] = v if isinstance(v, tuple) else tuple(int(x) for x in str(v).replace(":", ",").split(",") if x)
            elif k == "p_arena_pages":
                kw[k] = None if v is None or str(v).lower() == "none" else int(v)
            elif k in ("p_exposed_kda_ms", "d_exposed_kda_ms"):
                kw[k] = None if v is None or str(v).lower() == "none" else float(v)
            elif isinstance(cur, int):
                kw[k] = int(v)
            elif isinstance(cur, float):
                kw[k] = float(v)
            else:
                kw[k] = str(v)
        return dataclasses.replace(self, **kw)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["p_profile"] = dict(self.p_profile)
        return d


# The roadmap-006 ladder (plan 13 hand-off): each rung adds one plan to the one before; run every rung with the harness's
# keep_host (plan 8, keep-on-hit) and the plan 10 rungs with the cost preset agentx_c003c_deep2048 (plan 10's estimated
# deep 2048-row steps) until plan 10 measures them. The prefill pool keeps the AGENTX_UC_C32 profile (90 pages, 8 KDA
# snapshot slots, 4 requests per group, its 2048 / 1024 / 512 chunk ladder, round robin) until plan 10; the decode pool
# runs today's 16-row verify (4 seats per group: the profile's spec_rows (16,), the 5-bucket spec ladder) until plan 11;
# the hand-off is the host tier's synchronous copy until plan 12. y1 comes from the decode pool's first iteration (the
# runtime of plans 12 / 15 seats a request at pos L-2 with its prompt-tail pair; the prototype streamed y1 at admission).
PLAN10_P_PROFILE = (("huge_chunk", 0), ("huge_from", 0), ("kda_snaps", 16), ("long_chunk", 0), ("rows_per_group", 8),
                    ("slots", 9), ("spec_rows", (16, 32)))  # (spec_rows: the tail pairs' shapes, priced 0 on P)
_P10 = dict(p_arena_pages=160, p_profile=PLAN10_P_PROFILE, p_pick="srf")
_P11 = dict(d_seats=8, d_rows=(16, 24, 32), d_spec_buckets=LADDER_131K, d_row_model="plan11")
# plan 12: >= 12 GB/s per chip out (3.0 GB/s per rank) and >= 13.5 in (3.375), overlapped, the cached prefix streamed
# from admission; exposed on the pools' clocks: the page gathers / scatters (glm5-trn2 j6: ~1.2 ms per 2 pages per rank)
# and the KDA state's
_P12 = dict(block=False, stream=True, out_bps_rank=3.0e9, in_bps_rank=3.375e9, p_exposed_ms_per_page=0.6,
            d_exposed_ms_per_page=0.6, exposed_kda_ms=1.0)
LADDER: dict[str, dict[str, Any]] = {
    "pd8": dict(d_seats=4, d_rows=(16,), first_token="iter"),
    "pd8_10": dict(d_seats=4, d_rows=(16,), first_token="iter", **_P10),
    "pd8_10_11": dict(first_token="iter", **_P10, **_P11),
    "pd8_10_11_12": dict(first_token="iter", **_P10, **_P11, **_P12),
    # the first P/D E2E (plan 15's stage 3 at the lead's 12-20 14:47Z ruling on plan 11): plans 8 + 10 + 11 + 12 with the
    # decode scheduler capped at 16 | 24 verify rows, i.e. at most 6 requests per DP group (plan 11 j53's replay)
    "pd8_10_11_12_c24": dict(first_token="iter", **_P10, **{**_P11, "d_seats": 6, "d_rows": (16, 24)}, **_P12),
    # plan 15's frozen 4,416 (the prototype's pd_r8_pcache_host16_48_900; with keep_host and the profile's kda_snaps 16)
    "plan15": dict(p_arena_pages=160),
}

# Calibration 005's pools (with cost_model.Glm5CostConfig.agentx_c005; `replay --calibration 005`). "005w": the same
# with j53's warm-form verify rows (cost side only).
CALIBRATIONS = ("004", "005", "005w")
# Plan 12's transport, j50 (762f7599, pd_xfer_summary.json sha256 9064339fefb4b391...), case (b), pair S (same node), the
# mean request (8 pages per rank + KDA + rings = 232,411,136 B per rank): out 77.78 ms (median over 1 / 2 / 4 / 8-page
# pieces) = 2.988 GB/s per rank; in 84.77 ms less the scatter-form KDA import (13.92 ms) plus the static form that plan
# 12 ships (j50's b_kda: 1.646 ms) = 72.50 ms = 3.206 GB/s per rank. Every P/D rung moves its requests at these rates
# (a blocking rung stalls its pools for them; an overlapped one only for the tail's latency).
C005_TRANSPORT = dict(out_bps_rank=2.988e9, in_bps_rank=3.206e9)
# Plan 12's overlap, j54 (16f671a4, pd_xfer_summary.json sha256 22e1a1e5b65e2c68...), case (c) with the static KDA import:
#   D: +0.967 ms per ~72 ms decode iteration carrying one import piece (<= 2 pages per rank; a mean request is 4 page
#      pieces + 1 tail piece with the KDA state and rings) -> 0.4835 ms per page per rank + 0.967 ms per request;
#   P: +0.46 % (+0.0395 ms per region) on a 90-region prefill chain carrying one mean export -> 3.555 ms per mean request,
#      split by bytes: 0.4090 ms per page per rank + 0.2830 ms for the KDA state and rings.
# Priced once per request on each pool's clock (no fractional inflation on top).
C005_OVERLAP = dict(block=False, stream=True, p_exposed_ms_per_page=0.4090, p_exposed_kda_ms=0.2830,
                    d_exposed_ms_per_page=0.4835, d_exposed_kda_ms=0.967, p_inflation=0.0, d_inflation=0.0)
# Plan 10's prefill-pool arena: j40's measured minimum free HBM, 2.156 GiB per rank -> 156 pages (its projected_pages).
# 246-250 pages are predicted with plan 10's scratchpad fix 84aa6695 (unmeasured: plan 10's job 4); price with
# `--pd p_arena_pages=248` as the labelled alternative.
C005_P_ARENA_PAGES = 156


def calibrate_pd(cfg: PDConfig, calibration: str = "004") -> PDConfig:
    """`cfg` at the given calibration: "004" as it is; "005" / "005w" with plan 12's measured transport (every P/D
    rung), its measured overlap (the rungs that overlap the hand-off) and plan 10's measured arena (the plan 10 rungs)."""
    if calibration not in CALIBRATIONS:
        raise KeyError(f"Unknown calibration {calibration!r}; choices: {', '.join(CALIBRATIONS)}")
    if calibration == "004":
        return cfg
    over: dict[str, Any] = dict(C005_TRANSPORT)
    if not cfg.block:
        over.update(C005_OVERLAP)
    if dict(cfg.p_profile) == dict(PLAN10_P_PROFILE):
        over["p_arena_pages"] = C005_P_ARENA_PAGES
    return cfg.with_overrides(over)


def pd_preset(name: str, calibration: str = "004") -> PDConfig:
    if name in ("proto", "default"):
        return calibrate_pd(PDConfig.proto(), calibration)
    if name not in LADDER:
        raise KeyError(f"Unknown P/D preset {name!r}; choices: proto, {', '.join(LADDER)}")
    return calibrate_pd(PDConfig().with_overrides(LADDER[name]), calibration)


class DecodeSched:
    """The decode pool's scheduler state (duck-types what the harness and the runner's stats read of a
    `ReplicaScheduler`)."""

    def __init__(self, groups: int, seats: int, arena: int):
        self.dp, self.rows, self.arena = groups, seats, arena
        self.live: list[list[dict]] = [[] for _ in range(groups)]
        self.used = [0] * groups
        self.ready: list = []  # heap (t_ready, seq, request)
        self.queue: deque = deque()
        self.stats = SchedStats()
        self.stats.prefill_steps_by_groups = []
        self.cache = None
        self.seq = 0
        self.max_live = 0
        self.wait_s = 0.0

    def idle(self) -> bool:
        return not self.ready and not self.queue and not any(self.live)

    def n_live(self) -> int:
        return sum(len(g) for g in self.live)


class DecodePool:
    """The decode pool as a replica of the runner (`replicas[-1]`): never a routing target."""

    def __init__(self, replica_id: int, sched: DecodeSched):
        self.replica_id, self.sched, self.clock = replica_id, sched, VirtualClock()
        self.held: list = []
        self.active_rids: set[int] = set()
        self.last_step_kind: str | None = None

    @property
    def load(self) -> int:
        return 10 ** 9  # (never the least-loaded replica)


def _i15_row_delta(cost_model, rows: int, shape_c: int, groups: int = 4) -> float:
    """The i15 formula's (rows - 16)-row verify step difference at bucket shape_c (pipelined, full width)."""
    def s_(b):
        return StepSummary(step_kind="verify", groups_total=groups, groups_busy=groups, decode_rows=groups * b,
                           decode_seqs=b, verify_blocks=b, draft_tokens=3, max_context=shape_c, mean_context=shape_c,
                           extra={"shape_b": b, "shape_c": shape_c, "pipelined": True})
    i15 = cost_model._i15_shares
    return i15._price_decode_or_verify(s_(rows)).total_ms - i15._price_decode_or_verify(s_(16)).total_ms


class PDSimRunner(Glm5SimRunner):
    """`Glm5SimRunner` with the P/D deployment (module docstring): `replicas[:p_replicas]` are the prefill pool,
    `replicas[-1]` (`dpool`) the decode pool."""

    def __init__(self, prof: S.Profile, cost_model=None, *, pd: PDConfig | None = None, **kw) -> None:
        pd = pd or PDConfig.proto()
        over: dict[str, Any] = dict(replicas=pd.p_replicas, coalesce=(1, 0), host_tier_gb=pd.p_host_gb)
        over.update(dict(pd.p_profile))
        if pd.p_arena_pages is not None:
            over["arena_tokens"] = int(pd.p_arena_pages) * 2048
        pprof = dataclasses.replace(prof, **over)
        super().__init__(pprof, cost_model, **kw)
        self.pd = pd
        self.k = self.mtp_k
        assert self.k > 0, "the P/D deployment hands off MTP requests (prompt[:L-2] + the tail pair)"
        self.al = float(S.MTP_AL_TABLE_DEFAULT[str(self.k)] if kw.get("mtp_al") is None else kw["mtp_al"])
        self.n_prefill = len(self.replicas)
        self.dpool = DecodePool(len(self.replicas), DecodeSched(pd.d_groups, pd.d_seats, int(pd.d_arena_tokens)))
        self.replicas.append(self.dpool)
        self.arrival_hint: Callable[[], float | None] | None = None  # the harness's next send time (idle bound)
        self.prompt_len: dict[int, int] = {}
        self.want: dict[int, int] = {}
        self.syn_s = self.syn_c = 0
        self.xfer_s: list[float] = []
        self.p_block_s = self.d_block_s = self.d_busy_s = 0.0
        self.d_iters = self.d_live_sum = 0
        self.d_rows_hist: dict[int, int] = {}
        self._delta: dict[tuple[int, int], float] = {}
        self._d_done: list[int] = []
        rows_table = getattr(self.cost_model, "verify_rows_table", None)
        self._row_tables = set(rows_table()) if callable(rows_table) else set()

    # ----------------------------------------------------------------------------------------------------- routing
    def route_targets(self) -> list:
        return self.replicas[:self.n_prefill]

    def submit(self, rid, prompt_ids, max_tokens, arrive_s, *, safe=None, salt=None, session_id=None, replica=None):
        """Every request enters the prefill pool with max_tokens 1 (its output is the decode pool's)."""
        self.want[rid] = int(max_tokens)
        self.prompt_len[rid] = len(prompt_ids)
        if replica is None or replica >= self.n_prefill:
            replica = min(self.replicas[:self.n_prefill], key=lambda r: (r.load, r.replica_id)).replica_id
        return super().submit(rid, prompt_ids, 1, arrive_s, safe=safe, salt=salt, session_id=None, replica=replica)

    # ---------------------------------------------------------------------------------------------------- hand-off
    def handoff_s(self, rid: int) -> tuple[float, float, float]:
        """(export s on the prefill clock, import s on the decode clock, extra latency s) of a request's hand-off: its
        bytes per rank at the pool rates; with `stream` the cached prefix left during the prefill (latency: the rest)."""
        n, pd = self.prompt_len[rid], self.pd
        if pd.xfer == "zero":
            return 0.0, 0.0, 0.0
        toks = n if pd.xfer == "full" else max(0, n - self._cached_by_rid.get(rid, 0))
        per_rank = (toks * PAGE_TOKEN_BYTES + KDA_STATE_BYTES) / float(TP_RANKS)
        exp_s, imp_s = per_rank / pd.out_bps_rank, per_rank / pd.in_bps_rank
        if not pd.stream:
            return exp_s, imp_s, 0.0
        tail = max(0, n - self._cached_by_rid.get(rid, 0))
        tail_rank = (tail * PAGE_TOKEN_BYTES + KDA_STATE_BYTES) / float(TP_RANKS)
        return exp_s, imp_s, tail_rank / pd.out_bps_rank + tail_rank / pd.in_bps_rank

    def _pages_per_rank(self, rid: int) -> int:
        """Physical pages of the request's prompt on its group's most loaded rank (CP-8 stripe)."""
        logical = -(-self.prompt_len[rid] // 2048)
        return -(-logical // TP_RANKS)

    # ------------------------------------------------------------------------------------------------ prefill pool
    def _pick_shortest(self, r) -> None:
        """p_pick "srf" (plan 10): each DP group's next chunk goes to its pending request with the fewest tokens left
        (the scheduler picks pre[g][rr[g] % len(pre[g])]; a sim-side pick, until the scheduler has one)."""
        sched = r.sched
        for g, grp in enumerate(sched.groups):
            pre = [s for s in grp if s.pos < s.pre]
            if pre:
                sched.rr[g] = min(range(len(pre)), key=lambda i: (pre[i].pre - pre[i].pos, i))

    def step_replica(self, r) -> list[int]:
        if r is self.dpool:
            return self.step_decode()
        if self.pd.p_pick == "srf":
            self._pick_shortest(r)
        plan = r.sched.plan()
        if plan is None:
            return []
        summary = summarize_plan(plan, dp=self.ecfg.dp, mtp_k=self.mtp_k, pipelined=False)
        if plan.kind == "prefill":
            cost = self.cost_model.price_step(summary)
        else:  # the prompt-tail pair: the prefill-only replica runs no verify (y1 is the decode pool's)
            kv_ops = getattr(self.cost_model, "_kv_ops_ms", None)
            ops_ms = kv_ops(summary) if kv_ops is not None else 0.0
            cost = StepCost(device_ms=0.0, kv_transfer_ms=ops_ms, breakdown={"host_kv_dma": ops_ms})
        step_ms = cost.total_ms
        if self.pd.p_inflation and plan.kind == "prefill":
            step_ms *= 1.0 + self.pd.p_inflation
        r.clock.advance_ms(step_ms)
        r.last_step_kind = plan.kind
        self.last_summary, self.last_cost = summary, cost
        self.total_steps += 1
        if plan.kind == "prefill":
            self.prefill_steps += 1
            self.prefill_device_s += cost.device_ms / 1e3
            self.prefill_tokens += summary.prefill_tokens
            ex = summary.extra or {}
            row = f"prefill {ex.get('shape_t') or summary.prefill_chunk}x{ex.get('shape_c') or summary.max_context}"
            self.busy_by_row[row] = self.busy_by_row.get(row, 0.0) + cost.total_ms / 1e3
        self.host_gap_s += cost.host_ms / 1e3
        self.kv_transfer_s += cost.kv_transfer_ms / 1e3
        for k, v in cost.breakdown.items():
            self.breakdown_s[k] = self.breakdown_s.get(k, 0.0) + v / 1e3
        self.host_kv_fills += summary.host_kv_fills
        self.host_kv_spills += summary.host_kv_spills
        if plan.kind == "prefill":
            emitted = r.sched.apply_tokens(plan, [1009] * r.sched.dp)
        elif plan.kind == "spec":
            info = [[(plan.spec["a_in"][g][i] if plan.spec["use"][g][i] else 0,) + (1009,) * (r.sched.k + 1)
                     for i in range(len(row))] for g, row in enumerate(plan.seqs)]
            emitted = r.sched.apply_spec(plan, info)
        else:
            emitted = r.sched.apply_tokens(plan, [[1009] * len(row) for row in plan.items])
        self._drain_admit_log(r)
        finished: list[int] = []
        now = r.clock.now_s
        pd, ds = self.pd, self.dpool.sched
        for rid, _tok, fin in emitted:
            if fin is None:
                continue
            r.active_rids.discard(rid)
            if self.want[rid] <= 1:  # y1 is the whole output (primers, warm-up turns): it ends on the prefill pool
                self._first(rid, now)
                self._emit(rid, now, 1)
                self._finish(rid, now)
                finished.append(rid)
                continue
            exp_s, imp_s, lat_s = self.handoff_s(rid)
            p_kda = pd.exposed_kda_ms if pd.p_exposed_kda_ms is None else pd.p_exposed_kda_ms
            if pd.block:
                r.clock.advance_ms(exp_s * 1e3)
                self.p_block_s += exp_s
            elif pd.p_exposed_ms_per_page or p_kda:
                ms = self._pages_per_rank(rid) * pd.p_exposed_ms_per_page + p_kda
                r.clock.advance_ms(ms)
                self.p_block_s += ms / 1e3
            if pd.block:
                t_ready = r.clock.now_s + 0.0 + imp_s
            elif pd.stream:
                t_ready = r.clock.now_s + lat_s
            else:
                t_ready = r.clock.now_s + exp_s + imp_s
            self.xfer_s.append(t_ready - now)
            ds.seq += 1
            heapq.heappush(ds.ready, (t_ready, ds.seq, dict(rid=rid, ctx=self.prompt_len[rid], out=0,
                                                           want=self.want[rid], imp_s=imp_s, t_ready=t_ready)))
            self.dpool.active_rids.add(rid)
        return finished

    # -------------------------------------------------------------------------------------------- request records
    def _first(self, rid: int, now: float) -> None:
        if rid not in self._first_tok_s:
            self._ttfts_ms.append(max(0.0, (now - self._arrived_s.get(rid, now)) * 1e3))
            self._first_tok_s[rid] = now
            self._cached_tokens += self._cached_by_rid.get(rid, 0)

    def _emit(self, rid: int, now: float, cnt: int) -> None:
        self._output_tokens += cnt
        prev = self._out_counts.get(rid, 0)
        self._out_counts[rid] = prev + cnt
        if prev:
            dt_ms = max(0.0, (now - self._last_tok_s[rid]) * 1e3)
            self._itls_ms.extend([dt_ms / cnt] * cnt)
        self._last_tok_s[rid] = now

    def _finish(self, rid: int, now: float) -> None:
        self._completed += 1
        n = self._out_counts.get(rid, 0)
        if n > 1 and rid in self._first_tok_s:
            self._tpots_ms.append(max(0.0, (now - self._first_tok_s[rid]) * 1e3) / (n - 1))

    # ------------------------------------------------------------------------------------------------- decode pool
    def _admit_d(self) -> None:
        d, ds, pd = self.dpool, self.dpool.sched, self.pd
        now = d.clock.now_s
        while ds.ready and ds.ready[0][0] <= now + 1e-12:
            ds.queue.append(heapq.heappop(ds.ready)[2])
        while ds.queue:
            q = ds.queue[0]
            need = q["ctx"] + q["want"] + 8
            room = [g for g in range(ds.dp) if len(ds.live[g]) < ds.rows and
                    (ds.used[g] + need <= ds.arena or not ds.live[g])]
            if not room:
                break
            g = min(room, key=lambda g: (len(ds.live[g]), ds.used[g], g))
            ds.queue.popleft()
            ds.wait_s += now - q["t_ready"]
            d_kda = pd.exposed_kda_ms if pd.d_exposed_kda_ms is None else pd.d_exposed_kda_ms
            if pd.block and q["imp_s"]:
                d.clock.advance_ms(q["imp_s"] * 1e3)
                self.d_block_s += q["imp_s"]
                now = d.clock.now_s
            elif not pd.block and (pd.d_exposed_ms_per_page or d_kda):
                ms = self._pages_per_rank(q["rid"]) * pd.d_exposed_ms_per_page + d_kda
                d.clock.advance_ms(ms)
                self.d_block_s += ms / 1e3
                now = d.clock.now_s
            if pd.stream and now > q["t_ready"] + 1e-9:  # it waited for a seat: its import starts now (plan 12: D
                q["join"] = now + q["imp_s"]  # imports once it has a seat and room), beside the pool's iterations
            q["need"] = need
            ds.live[g].append(q)
            ds.used[g] += need
            if pd.first_token == "admit":  # y1 streams at admission (the prototype)
                self._first(q["rid"], now)
                self._emit(q["rid"], now, 1)
                q["out"] = 1
                if q["out"] >= q["want"]:
                    self._finish_d(g, q, now)
            else:  # y1 from the request's first iteration (its prompt-tail pair)
                q["tail"] = True

    def _finish_d(self, g: int, q: dict, now: float) -> None:
        ds = self.dpool.sched
        ds.live[g].remove(q)
        ds.used[g] -= q["need"]
        self.dpool.active_rids.discard(q["rid"])
        self._finish(q["rid"], now)
        self._d_done.append(q["rid"])

    def _v16(self, n_rows: int, ctxs: list[int], shape_c: int, groups_busy: int) -> StepCost:
        s = StepSummary(step_kind="verify", groups_total=4, groups_busy=min(4, groups_busy), decode_rows=min(n_rows, 64),
                        decode_seqs=min(n_rows // 4, 16), verify_blocks=min(n_rows // 4, 16), draft_tokens=3,
                        max_context=max(ctxs), mean_context=int(sum(ctxs) / len(ctxs)),
                        extra={"shape_b": 16, "shape_c": shape_c, "pipelined": True})
        return self.cost_model.price_step(s)

    def row_delta_ms(self, rows: int, shape_c: int) -> float:
        """The (rows - 16)-row step difference at bucket shape_c without a row table (`d_row_model`, x d32_scale)."""
        key = (rows, shape_c)
        if key not in self._delta:
            if self.pd.d_row_model == "plan11":
                extra = 0.75 * (rows - 16) + 1.40e-3 * (rows - 16) * max(0, shape_c - 32768) / 1024.0
            elif self.pd.d_row_model == "i15":
                extra = _i15_row_delta(self.cost_model, 32, shape_c) * (rows - 16) / 16.0
            else:
                raise ValueError(f"d_row_model {self.pd.d_row_model!r}: 'i15' | 'plan11'")
            self._delta[key] = extra
        return self.pd.d32_scale * self._delta[key]

    def price_iteration(self, live: list[dict], ctxs: list[int], shape_c: int, busy: int, rows: int) -> StepCost:
        n = len(live)
        if rows == 16:
            return self._v16(4 * n, ctxs, shape_c, busy)
        if rows in self._row_tables:
            return self.cost_model.price_step(StepSummary(
                step_kind="verify", groups_total=4, groups_busy=min(4, busy), decode_rows=(self.k + 1) * n,
                decode_seqs=n, verify_blocks=n, draft_tokens=self.k, max_context=max(ctxs),
                mean_context=int(sum(ctxs) / n), extra={"shape_b": rows, "shape_c": shape_c, "pipelined": True}))
        c16 = self._v16(min(4 * n, 64), ctxs, shape_c, busy)
        extra_ms = self.row_delta_ms(rows, shape_c)
        return StepCost(device_ms=c16.device_ms + extra_ms, host_ms=c16.host_ms,
                        breakdown={**{k: v for k, v in c16.breakdown.items()},
                                   "decode_moe": c16.breakdown.get("decode_moe", 0.0) + extra_ms})

    def _commit(self, tail: bool) -> int:
        """The synthetic acceptance's next verify step: its committed tokens (error diffusion at AL)."""
        c = 1 if tail else int(self.al * (self.syn_s + 1) - self.syn_c + 0.5)
        c = min(max(c, 1), self.k + 1)
        self.syn_s += 1
        self.syn_c += c
        st = self.dpool.sched.stats
        st.spec_verify_steps += 1
        st.spec_committed_tokens += c
        return c

    def _wait(self, t_next: float) -> None:
        """An idle decode pool: on to t_next (the next hand-off, or a seated import's end), bounded by the busy
        prefill replicas' clocks and the harness's next arrival (a hand-off they cause may come first), at least 1 ms."""
        d = self.dpool
        bounds = [t_next] + [r.clock.now_s for r in self.replicas[:self.n_prefill] if not r.sched.idle()]
        nxt = self.arrival_hint() if self.arrival_hint is not None else None
        if nxt is not None:
            bounds.append(nxt)
        tgt = min(bounds)
        if tgt <= d.clock.now_s + 1e-9:
            tgt = min(t_next, d.clock.now_s + 1e-3)
        d.clock.advance_to(tgt)
        self._admit_d()

    def step_decode(self) -> list[int]:
        d, ds = self.dpool, self.dpool.sched
        self._d_done = []
        self._admit_d()
        if not ds.n_live():
            if ds.ready:
                self._wait(ds.ready[0][0])
            return list(self._d_done)
        t0 = d.clock.now_s
        seated = [[q for q in g if q.get("join", 0.0) <= t0 + 1e-12] for g in ds.live]  # (imports still running: out)
        live = [q for g in seated for q in g]
        if not live:  # every seat's import is still running
            self._wait(min([q["join"] for g in ds.live for q in g] + ([ds.ready[0][0]] if ds.ready else [])))
            return list(self._d_done)
        n = len(live)
        ctxs = [q["ctx"] + q["out"] for q in live]
        cmax = max(ctxs)
        buckets = self.pd.d_spec_buckets
        shape_c = next((b for b in buckets if b >= cmax + 4), buckets[-1])
        busy = sum(1 for g in seated if g)
        per_g = max(len(g) for g in seated)
        rows = next((b for b in sorted(self.pd.d_rows) if b >= per_g * (self.k + 1)), max(self.pd.d_rows))
        cost = self.price_iteration(live, ctxs, shape_c, busy, rows)
        step_ms = cost.total_ms * (1.0 + self.pd.d_inflation) if self.pd.d_inflation else cost.total_ms
        d.clock.advance_ms(step_ms)
        now = d.clock.now_s
        row = f"verify{rows} x{shape_c}"
        self.verify_steps += 1
        self.decode_device_s += cost.device_ms / 1e3
        self.host_gap_s += cost.host_ms / 1e3
        self.d_busy_s += cost.total_ms / 1e3
        self.d_iters += 1
        self.d_live_sum += n
        self.d_rows_hist[rows] = self.d_rows_hist.get(rows, 0) + 1
        ds.max_live = max(ds.max_live, n)
        for k, v in cost.breakdown.items():
            self.breakdown_s[k] = self.breakdown_s.get(k, 0.0) + v / 1e3
        self.busy_by_row[row] = self.busy_by_row.get(row, 0.0) + cost.total_ms / 1e3
        dd = self.dec_ctx.setdefault(shape_c, [0, 0.0])
        dd[0] += 1
        dd[1] += cost.total_ms
        st = ds.stats
        st.spec_iterations += 1
        st.steps_decode += 1
        st.decode_ctx_hist[shape_c] = st.decode_ctx_hist.get(shape_c, 0) + 1
        for g in range(ds.dp):
            for q in list(seated[g]):
                tail = q.pop("tail", False)
                c = self._commit(tail)
                c = min(c, q["want"] - q["out"])
                if tail:
                    self._first(q["rid"], now)
                q["out"] += c
                self._emit(q["rid"], now, c)
                if q["out"] >= q["want"]:
                    self._finish_d(g, q, now)
        self._admit_d()
        return list(self._d_done)

    def idle(self) -> bool:
        return all(r.sched.idle() and not r.held for r in self.replicas)

    # --------------------------------------------------------------------------------------------------- reports
    def pd_stats(self) -> dict[str, Any]:
        """Whole-run P/D counters (warm-up included)."""
        ds = self.dpool.sched
        xs = sorted(self.xfer_s)
        return {
            "config": self.pd.to_dict(),
            "d_iters": self.d_iters,
            "d_live_mean": self.d_live_sum / max(1, self.d_iters),
            "d_live_max": ds.max_live,
            "d_rows_hist": {str(k): v for k, v in sorted(self.d_rows_hist.items())},
            "d_busy_s": self.d_busy_s,
            "p_block_s": self.p_block_s,
            "d_block_s": self.d_block_s,
            "handoffs": len(xs),
            "xfer_s_p50": xs[len(xs) // 2] if xs else None,
            "xfer_s_p90": _percentile(xs, 90.0) if xs else None,
            "xfer_s_max": xs[-1] if xs else None,
            "d_queue_wait_s": ds.wait_s,
            "d_spec_al": ds.stats.spec_committed_tokens / ds.stats.spec_verify_steps if ds.stats.spec_verify_steps else 0.0,
        }
