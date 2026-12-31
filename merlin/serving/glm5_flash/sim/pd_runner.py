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
  runtime       calibration 006 (`PDConfig.handoff` "runtime", `RUNTIME_HANDOFF`): the hand-off as integration B's
                runtime (0c843099) runs it and j75 measured it. A prefilled request keeps its prefill slot and extent
                (`PrefillOnlyScheduler`); the router gives it an extent in its node's hand-off arena (first fit, FIFO:
                backpressure); its export then moves one piece per prefill step in flight on its group (all at once on
                an idle pool), the slot is freed, the decode pool seats it (FIFO), imports one piece per iteration and
                joins it to the next fresh iteration (a drain), whose first row is its prompt-tail pair (y1). Every
                request, the warm-up's too, takes y1 from the decode pool. The latency path above stays for "latency".
                Plan 31's threaded export (`rt_export_mode` "threaded", preset pd_d1: integration D1): the record's
                copies on its group's helper threads, the slot freed at the event, the decode pool's import on TAIL.
  calibration 007  (`C007_RUNTIME`, integration D1's j95): the "pd_export" event one prefill step after "pd_ready"
                (`rt_export_start` "pump"), the decode pool's contiguous first-fit stripe arena (`d_arena_fit` "stripe";
                FIFO: a deep head holds the queue), each request's stage times (`request_record` "stages") and the
                router's samples as the runtime takes them (`pd_stats` "router_ms"); the frontend's pre-submit time is
                the harness's (agentx_harness `frontend`).
  plan 41       `d_admit` "backfill": the decode-only admission's EASY backfilling as DecodeScheduler admit "backfill"
                serves it (the AGENTX_UC_C32_PD_D profile's; tests/test_pd_admit.py drives both with the same arrivals
                and checks the same seats), its telemetry as /state's (`pd_stats` "d_admit").
  E's price     (calibration 008's worker; what-ifs, off by default) `link_late`: plan 42 step 3's late prefill-leader
                exchange on the link what-if (`link_buf`); `d_step_delta_at`: a decode-iteration saving per (rows,
                bucket) shape; the harness reports each pool's stepped seconds and share of window + grace and the
                prefill steps' busy DP groups (`pd["window"]`); `p_host_pool_gb`: plan 44's pool-wide host budget
                (802bc1d2) on the prefill pool, the service's own option. Every preset is the sim's own constant: a
                replay of j75 / j95 never reads the live tree's P/D profiles (plan 41's backfill, plan 42's late
                exchange, plan 44's pool).
Accounting is the base runner's: TTFT from the arrival to y1, TPOT over the request's tokens after y1, tok/s/chip over
16 chips (`cost_model.cfg.chips`). Not modeled: the router's own latency, D-side prefix retention, the hand-off's host
DRAM, the prefill pool's HBM (its page / snapshot counts are inputs); "runtime" also leaves out the decode pool's repack
drains and the hand-off pieces' own wall time under a step (their exposed device time is calibration 005's j54 terms).
"""

from __future__ import annotations

import dataclasses
import heapq
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.scheduler import ARENA_PAGE, ReplicaScheduler, SchedStats, arena_span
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
    # what-if (plan 44, 802bc1d2; worker-p44's knob): the prefill profile's Profile.host_pool_gb, GiB of host DRAM over
    # the pool's ranks: the service's own pool-wide budget (settings.host_pool_bytes -> PrefixCache(host_pool_bytes=),
    # p_host_gb then each DP group's cap per rank; AGENTX_UC_C32_PD_P serves 512 with a 32 GiB cap). 0: off (plan 2's
    # per-group rule, every measured run's)
    p_host_pool_gb: float = 0.0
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
    # calibration 006: "latency" (calibrations 004 / 005: the hand-off is its bytes' latency, the prefill slot frees at
    # the last chunk, primers and warm-up turns end on the prefill pool) | "runtime" (the 8P:8D runtime as integration
    # B 0c843099 runs it, `RUNTIME_HANDOFF`: export paced by the prefill steps after the prefill, the prefill slot and
    # extent held meanwhile, the router's hand-off arenas, the decode pool's paced import and its join drains)
    handoff: str = "latency"
    d_join_sync: bool = False  # "runtime": an imported request's join drains the pipeline (that iteration is synchronous)
    # "runtime" pacing (RUNTIME_HANDOFF's values; what-ifs: --pd rt_export_pages=4, rt_export_paced=false, rt_arena_gb=64)
    rt_export_pages: int = 2  # pages per export piece (pd_xfer.GATHER_PAGES)
    rt_export_extra: int = 3  # + pieces per export (rings, KDA gathers, the last read)
    rt_export_paced: bool = True  # one piece per group per prefill step in flight (False: the whole export at once)
    rt_import_pages: int = 2  # pages per import piece (HandoffXfer max_pages)
    rt_import_extra: int = 2
    rt_arena_gb: float = 32.0  # hand-off arena per NUMA node (pd_router.DEVICE_ARENA_GB)
    # what-ifs on the pools' step prices (bounds for levers the sim does not model): x the prefill pool's steps,
    # + ms on every decode-pool iteration (negative: a saving)
    p_step_scale: float = 1.0
    d_step_delta_ms: float = 0.0
    d_step_delta16_ms: float = 0.0  # + ms on the 16-row decode iterations only (plans 31 / 35's what-ifs)
    d_step_delta24_ms: float = 0.0  # + ms on the 24-row decode iterations only (pd_d1: plan 34's -2.98)
    # plan 31 (planner-export; j80 / j86's served loopbacks): a prefill-pool step that starts with threaded export
    # copies in flight on exactly one DP group is inflated x(1 + p_export_infl_one) + p_export_add_one_ms, with two or
    # more groups x(1 + p_export_infl_multi) + p_export_add_multi_ms (the pool steps in lockstep: every group pays it)
    p_export_infl_one: float = 0.0
    p_export_infl_multi: float = 0.0
    p_export_add_one_ms: float = 0.0
    p_export_add_multi_ms: float = 0.0
    # plan 31 (planner-export's what-if, committed with calibration 007): the export's mode. "paced" (0c843099: one
    # piece per group per prefill step) | "threaded": every gather of the record launched at the pd_export event (in
    # waves of at most rt_export_budget_gb of outputs per rank), the D2H copies on a per-rank helper thread at
    # out_bps_rank x rt_export_rate_scale, serialized per DP group; the export completes at the first prefill-pool pump
    # (step end) at or after its copies' end, and at least waves + rt_export_lag_steps pumps after it began (idle pool:
    # at the copies' end). rt_export_slot "done": the prefill slot frees at completion | "launch": at the event
    # (one-wave records). rt_import_trigger "pump": the decode pool gets it at that pump | "written": at its copies' end
    # (the router's poll).
    rt_export_mode: str = "paced"
    rt_export_budget_gb: float = 1.0
    rt_export_rate_scale: float = 1.0
    rt_export_lag_steps: int = 0
    rt_export_slot: str = "done"
    rt_import_trigger: str = "pump"
    rt_export_pair: bool = False  # the partner DP group (same PCIe switches) copying halves the rate meanwhile
    # "route" (calibrations <= 006): the export event (the copies, a "launch" slot release, the paced pieces' queue) at
    # the router's extent | "pump" (calibration 007): at the prefill pool's next pump after it (the runtime applies
    # "pd_export" one step after "pd_ready"; an idle pool at once)
    rt_export_start: str = "route"
    # calibration 007: the decode pool's arena admission. "sum" (calibrations <= 006: a group takes a request while its
    # requests' context + output + 8 tokens fit the group's arena, an empty group any) | "stripe" (the decode-only
    # scheduler's, 4e5f1a40 pd_sched.DecodeScheduler on ReplicaScheduler: a contiguous first fit of the request's
    # `arena_span` (prompt + max_tokens + the verify's overshoot, whole stripes of arena_cp pages = 16,384 tokens) in
    # the group's free ranges above the scratch stripe, freed and merged when the request finishes)
    d_arena_fit: str = "sum"
    # calibration 007: the prefill replica stays active while an export is pending on it (its loop pumps the copies
    # to their end); calibrations <= 006 let a threaded export whose slot was freed at its event wait for the
    # replica's next step, never taken once nothing else was left (a stalled primer phase at some seeds)
    p_active_exports: bool = False
    # the decode admission's order ("runtime"): "fifo" (DecodeScheduler admit "fifo", D1: a head that fits nowhere holds
    # the queue) | "backfill" (plan 41, DecodeScheduler admit "backfill": the oldest request that fits nowhere reserves
    # the group that clears first for it, the others are seated wherever they fit without moving that clearance later;
    # `_admit_d_runtime`, DecodeSched.clears / no_delay) | "skip" (what-if, calibration 007's ceiling: the first queued
    # request that fits is seated, a deep head waits unbounded); x every decode-pool iteration (the design study's
    # crude pool scaling for other P:D chip splits, with d_groups and p_step_scale)
    d_admit: str = "fifo"
    d_step_scale: float = 1.0
    # plan 41 ("backfill"): a request tested in the holder's group ends its output plus its streamed import's iterations
    # x (k + 1) tokens later (DecodeScheduler._margin, the served rule); False: no margin (planner-admit's frozen
    # what-if, admit3_on_063d1160.diff's d_admit "reserve" + d_resv_rule "nodelay")
    d_backfill_margin: bool = True
    # what-if, not calibrated (calibration-007.json "residual"): the pool leaders' links (service/link.py: pickled
    # frames over a socketpair; a busy leader drains what the socket holds at its one event exchange per step, an idle
    # one drains until a message is whole). link_buf: bytes a busy leader takes per exchange (0: every message applies
    # at once, calibrations <= 007; the host's socket buffer is 212,992 B); link_bpt: bytes per prompt token of the
    # "add" (prefill pool) and "pd_import" (decode pool: the router sends the whole prompt) frames (2.9: pickled GLM
    # token ids of code-heavy text); link_hdr: bytes per frame
    link_buf: int = 0
    link_bpt: float = 2.9
    link_hdr: int = 160
    # what-if (calibration 008's worker, for integration E's price; plan 42 step 3, 624e4295 worker.serve): the prefill
    # leader's late exchange with link_buf, a second read of its link at launch + link_late x the step (plan 42's
    # LATE_FRAC 0.75) whose frames apply after that step's collect, so a frame that arrived by then is planned into the
    # next step instead of the one after. All or nothing, as the served rule: every frame that arrived by then (FIFO)
    # if reading them (LATE_COST_MS + LATE_NS_PER_BYTE per byte) ends LATE_GUARD_MS before the step's end, on steps of
    # at least LATE_FLOOR_MS; otherwise they wait for the next step's exchange. 0: off (calibrations <= 007).
    link_late: float = 0.0
    # what-if (calibration 008's worker, for integration E's price): + ms on the decode-pool iterations of single
    # (rows, bucket) shapes, ((rows, bucket, ms), ...), on top of the d_step_delta* terms: a lever priced by shape (plan
    # 40's site program only at the buckets where the D pool serves level 2 today; plan 25's per-shape savings).
    # CLI: --pd d_step_delta_at=16x262144=-4.2/24x786432=-10.4 (";" also separates shapes). (): none.
    d_step_delta_at: tuple = ()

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
            elif k == "d_step_delta_at":
                kw[k] = delta_at(v)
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
# Integration D1 (plan 35, 4e5f1a40, measured j95): rung B's pools (pd8_10_11_12_c24) with plan 31's threaded P->D
# export (step 2b, 0c1c1637: the gathers launched ahead, the D2H on a helper thread, the slot freed at the event, the
# import on TAIL; j86's measured prefill-step inflation with copies in flight on one DP group x1.02198, on two or more
# x1.06518, which includes the gathers' exposed time: no j54 exposed price) and plan 34's native M-96 decode MoE (-2.98
# ms per 24-row iteration). Price with the cost preset agentx_c006_pd_cp (C-prime's verify rows: rung B's less plan 9's
# fuse 2, j64). With --calibration 006 this is planner-export's frozen D1 prediction (plan 35, 12-21 23:37Z) bit for
# bit.
PD_D1 = dict(rt_export_mode="threaded", rt_export_slot="launch", rt_import_trigger="written",
             p_export_infl_one=0.02198, p_export_infl_multi=0.06518, d_step_delta24_ms=-2.98)
LADDER["pd_d1"] = dict(LADDER["pd8_10_11_12_c24"], **PD_D1)

# Calibration 005's pools (with cost_model.Glm5CostConfig.agentx_c005; `replay --calibration 005`). "005w": the same
# with j53's warm-form verify rows (cost side only).
CALIBRATIONS = ("004", "005", "005w", "006", "007")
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

# Calibration 006 (glm-agentx-uc-c32 plan 13, 2026-12-21; merlin.records calibration-006.json): the hand-off as the
# 8P:8D runtime of integration B (0c843099: service/pd_router.py, pd_sched.py, pd_xfer.py stage 3) runs it, from the
# first P/D E2E j75 (export_ms p50 8,958 / p90 39,829 ms, ready_to_import_ms p50 11,531 / p90 47,566, backpressure 123,
# early_finish 355: every request, warm-up turns included, takes its first token from the decode pool):
#   prefilled   PrefillScheduler keeps a request whose last chunk ran in its slot and extent ("pd_ready"); nothing
#               decodes on the prefill pool (no tail-pair iteration there)
#   extent      the router allocates its record (8 rank slices: the rank's pages x PAGE_BYTES_RANK + its KDA state) in
#               the hand-off arena of its prefill group's NUMA node (pd_roles.arena_of: groups 0-1 node 1, 2-3 node 0;
#               32 GiB each, DEVICE_ARENA_GB), FIFO per arena: a request that does not fit waits (backpressure),
#               keeping its prefill slot; an extent is freed when the decode pool's import is in
#   export      "pd_export" queues the export on its prefill DP group (FIFO per group): pd_xfer.RankXfer.pump moves one
#               piece of each group's head export per prefill step in flight (every piece left when the pool runs no
#               step); pieces = ceil(the rank's pages / GATHER_PAGES 2) + 3 (rings, KDA, the last read). Then the slot
#               is freed (handed_off) and the request queues on the decode pool
#   import      the decode-only admission seats the queue's head (FIFO; the least loaded group with a seat and arena
#               room, ties to the prefill group's node); one import piece per group's head per decode iteration (all
#               at once on an idle pool), pieces = ceil(pages / 2) + 2; the request joins the next fresh iteration
#               (a pipeline drain: `d_join_sync`), whose first row verifies its prompt-tail pair (y1)
RUNTIME_HANDOFF = dict(export_gather_pages=2, export_extra=3, import_pages=2, import_extra=2, arenas=2,
                       arena_bytes=32 * 2 ** 30, p_group_arena=(1, 1, 0, 0), d_group_node=(0, 0, 1, 1),
                       p_group_node=(1, 1, 0, 0))
PAGE_BYTES_RANK = 26738688  # one arena page on one rank: 12 DSA layers' latent + pooled keys (j31 engine page)
KDA_BYTES_RANK = 18452480  # one request's KDA state on one rank (34 layers' conv + fp32 ssm at TP8)
# j75's prefill pool ran a host tier of 8 GiB per rank ("prefix reuse on: ... host tier 8.00 GiB per rank",
# rank_r0_00.log); calibrations 004 / 005 gave it 16
C006_P_HOST_GB = 8.0
C006_HANDOFF = dict(handoff="runtime", d_join_sync=True, p_host_gb=C006_P_HOST_GB)

# Calibration 007 (glm-agentx-uc-c32 plan 13, 2026-12-22; merlin.records calibration-007.json): calibration 006 plus two
# mechanics of the P/D runtime that calibration 006 left out, located in 4e5f1a40's code and checked against integration
# D1's measured E2E j95 (and B's j75):
#   export event   the prefill pool applies a request's "pd_export" one step after its "pd_ready" (worker.serve: the
#                  router's reply to a report sent after step N's collect reaches the leader at step N + 1's event
#                  exchange, which runs before N + 1's collect; the events apply after it; an idle pool at once):
#                  rt_export_start "pump" (j95 export_ms p50 737 / written_ms p50 811: the sim 715 / 777; calibration
#                  006 put the event at the extent: 0 / 60). The paced export (rung B) queues then too.
#   decode arena   the decode-only admission's arena is ReplicaScheduler's (pd_sched.DecodeScheduler._room): a
#                  contiguous first fit of the request's arena_span in whole stripes (16,384 tokens) above the scratch
#                  stripe, FIFO (a head that fits nowhere holds the queue): d_arena_fit "stripe". Calibration 006's
#                  "sum" let a deep request into any group whose requests' tokens summed below the arena (no
#                  fragmentation, no rounding), so the deep requests' head-of-line convoys (j95: 9.0% of the short
#                  requests wait > 15 s) did not form.
#   pending export the prefill replica stays active while an export is pending (p_active_exports): a threaded
#                  export frees its slot at the event, and the pool's loop pumps its copies to the end even when no
#                  chunk is left (calibration 006 parked it until the next arrival, or for good at the end of a phase).
# and, in the harness (agentx_harness `frontend`, every deployment), the frontend's pre-submit time.
C007_RUNTIME = dict(rt_export_start="pump", d_arena_fit="stripe", p_active_exports=True)
# The frontend's pre-submit time (ms, us per prompt token): the client's request_ack - request_start (the body read, the
# chat template, the tokenizer, the route table) over the window's requests, least squares: j95 11.0 ms + 2.499 us,
# j96 3.6 + 2.772, j75 15.4 + 2.298, j74 29.9 + 2.577 (mean 0.22-0.26 s per request at ~90k tokens)
C007_FRONTEND = (11.0, 2.5)

# Plan 42 step 3's late exchange as integration E1 (ff99c16f) serves it (service/settings.py LATE_*, worker.serve),
# pinned here so a replay keeps them whatever a later tree sets: the read at LATE_FRAC of the step; none on steps under
# LATE_FLOOR_MS; the pending bytes taken only if LATE_COST_MS + LATE_NS_PER_BYTE each end LATE_GUARD_MS before the
# step's end (`PDConfig.link_late`).
LATE_FRAC = 0.75
LATE_FLOOR_MS = 250.0
LATE_GUARD_MS = 5.0
LATE_COST_MS = 2.0
LATE_NS_PER_BYTE = 60.0


def delta_at(v) -> tuple:
    """`PDConfig.d_step_delta_at` from ((rows, bucket, ms), ...) or "RxC=ms/RxC=ms" ("/" or ";" between shapes) ->
    ((rows, bucket, ms), ...), sorted; one entry per shape."""
    if isinstance(v, str):
        items = []
        for part in v.replace(";", "/").split("/"):
            if part.strip():
                shape, _, ms = part.partition("=")
                rows, _, bucket = shape.strip().lower().partition("x")
                items.append((rows, bucket, ms))
        v = items
    out = tuple(sorted((int(r), int(c), float(ms)) for r, c, ms in v))
    if len({(r, c) for r, c, _ in out}) != len(out):
        raise ValueError(f"d_step_delta_at: one entry per (rows, bucket): {out}")
    return out


def _pcts(xs) -> dict:
    """n, p50, p90 and max of a sample (pd_router's and DecodeScheduler's definition); {"n": 0} when empty."""
    xs = sorted(xs)
    return dict(n=len(xs), p50=xs[len(xs) // 2], p90=xs[min(len(xs) - 1, int(0.9 * len(xs)))], max=xs[-1]) \
        if xs else dict(n=0)


def rank_pages(n: int, cp: int = 8, tp: int = TP_RANKS) -> int:
    """The largest per-rank page count of a request prefilled to n positions (pd_xfer.own_pages: page p on rank p %
    cp, the extent on a whole stripe)."""
    k = -(-int(n) // 2048)
    return -(-k // cp) if cp > 1 else k


def record_bytes(n: int) -> int:
    """A request's hand-off record (its extent: TP8 slices of the largest rank's pages + the KDA state)."""
    return TP_RANKS * (rank_pages(n) * PAGE_BYTES_RANK + KDA_BYTES_RANK)


class FirstFitArena:
    """pd_handoff.ExtentAllocator (0c843099) on byte runs: contiguous first fit, frees coalesced (a large record can
    wait while the arena's total free bytes would hold it)."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.free_runs: list[list[int]] = [[0, self.capacity]]  # [start, end), sorted
        self.used = 0

    def alloc(self, nbytes: int) -> int | None:
        for run in self.free_runs:
            if run[1] - run[0] >= nbytes:
                at = run[0]
                run[0] += nbytes
                if run[0] == run[1]:
                    self.free_runs.remove(run)
                self.used += nbytes
                return at
        return None

    def free(self, at: int, nbytes: int) -> None:
        self.used -= nbytes
        self.free_runs.append([at, at + nbytes])
        self.free_runs.sort()
        merged = [self.free_runs[0]]
        for lo, hi in self.free_runs[1:]:
            if lo == merged[-1][1]:
                merged[-1][1] = hi
            else:
                merged.append([lo, hi])
        self.free_runs = merged


class PrefillOnlyScheduler(ReplicaScheduler):
    """pd_sched.PrefillScheduler (0c843099) on this tree's ReplicaScheduler: nothing decodes on the prefill pool (the
    alternation, the coalescing hold and decode priority wait for no decode), and a request whose prefill is done keeps
    its slot and extent until `handed_off` (its export is done). Bound to a replica's scheduler instance by
    `PrefillOnlyScheduler.bind` (the runner builds plain ReplicaSchedulers)."""

    @classmethod
    def bind(cls, sched: ReplicaScheduler, pending=None) -> None:
        sched.__class__ = cls
        sched.ready = {}  # rid -> prefilled Seq waiting for its hand-off
        sched.pending = pending  # () -> exports still on this replica (its slots may be free: plan 31's "launch")

    def idle(self) -> bool:
        """Idle only once no export is left on the replica (a threaded export frees the slot at its event, and its
        completion needs the pool's pump: an idle replica is never stepped)."""
        return super().idle() and not (self.pending is not None and self.pending())

    def _decoding(self) -> bool:
        return False

    def deferring(self) -> bool:
        return False

    def _plan(self):
        if not any(s.pos < s.pre for grp in self.groups for s in grp):
            return None  # prefilled requests wait for their hand-off: no decode step / MTP iteration here
        return super()._plan()

    def take_prefilled(self) -> list:
        """The requests whose prefill is done since the last call, each once (admission order within a group)."""
        out = []
        for grp in self.groups:
            for s in grp:
                if s.pos >= s.pre and not s.done and s.rid not in self.ready:
                    self.ready[s.rid] = s
                    out.append(s)
        return out

    def handed_off(self, rid: int) -> bool:
        """The prefill-only completion: the slot is freed and the extent goes back to the prefix cache."""
        s = self.ready.pop(rid, None)
        if s is None:
            return False
        s.done = True
        del self.by_rid[rid]
        self.groups[s.group].remove(s)
        self.free[s.group].append(s.slot)
        self._release(s)
        self._admit()
        return True


def calibrate_pd(cfg: PDConfig, calibration: str = "004") -> PDConfig:
    """`cfg` at the given calibration: "004" as it is; "005" / "005w" with plan 12's measured transport (every P/D
    rung), its measured overlap (the rungs that overlap the hand-off) and plan 10's measured arena (the plan 10 rungs);
    "006" + the runtime's hand-off (C006_HANDOFF) on the streamed rungs (a threaded export without the j54 exposed
    price: its measured inflation includes it); "007" + C007_RUNTIME (the export event, the decode arena)."""
    if calibration not in CALIBRATIONS:
        raise KeyError(f"Unknown calibration {calibration!r}; choices: {', '.join(CALIBRATIONS)}")
    if calibration == "004":
        return cfg
    over: dict[str, Any] = dict(C005_TRANSPORT)
    if not cfg.block:
        over.update(C005_OVERLAP)
    if dict(cfg.p_profile) == dict(PLAN10_P_PROFILE):
        over["p_arena_pages"] = C005_P_ARENA_PAGES
    if calibration in ("006", "007") and not cfg.block:  # the streamed runtime (plan 15 stage 3) as j75 ran it
        over.update(C006_HANDOFF)
        if cfg.rt_export_mode == "threaded":  # (plan 31: its measured step inflation includes the gathers)
            over.update(p_exposed_ms_per_page=0.0, p_exposed_kda_ms=0.0)
        if calibration == "007":
            over.update(C007_RUNTIME)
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

    def __init__(self, groups: int, seats: int, arena: int, fit: str = "sum", k: int = 3):
        self.dp, self.rows, self.arena = groups, seats, arena
        self.live: list[list[dict]] = [[] for _ in range(groups)]
        self.used = [0] * groups
        if fit not in ("sum", "stripe"):
            raise ValueError(f"d_arena_fit {fit!r}: 'sum' | 'stripe'")
        self.fit_mode, self.k = fit, k
        self.gran = ARENA_PAGE * TP_RANKS  # one CP-8 stripe (ReplicaScheduler.gran on the decode replica)
        self.space = [[[self.gran, arena]] for _ in range(groups)]  # [0, gran): the scratch stripe
        self.fit_waits = 0  # admissions refused for a group with a seat but no contiguous room (stripe)
        self.ready: list = []  # heap (t_ready, seq, request)
        self.queue: deque = deque()
        self.stats = SchedStats()
        self.stats.prefill_steps_by_groups = []
        self.cache = None
        self.seq = 0
        self.max_live = 0
        self.wait_s = 0.0
        self.imp: list[deque] = [deque() for _ in range(groups)]  # "runtime": seated imports per group (FIFO)
        # plan 41 (d_admit "backfill"): the reservation (holder rid, group, its span, iteration, time) and the served
        # telemetry (DecodeScheduler stats.admit; the waits in iterations and seconds)
        self.resv: tuple | None = None
        self.admit = dict(blocked_iters=0, bypass=0, bypass_resv=0, resv=0, resv_kept=0)
        self.waits: dict[str, list] = {"queue_wait_iters": [], "holder_wait_iters": [], "queue_wait_s": [],
                                       "holder_wait_s": []}
        self.blocked_at = -1

    def idle(self) -> bool:
        return (not self.ready and not self.queue and not any(self.live) and not any(self.imp)
                and not getattr(self, "link", None))

    def load(self, g: int) -> int:
        """Group g's requests: decoding, or seated with their import on the way."""
        return len(self.live[g]) + len(self.imp[g])

    def n_live(self) -> int:
        return sum(len(g) for g in self.live)

    # calibration 007 ("stripe"): ReplicaScheduler._need / _fit / _take / _release on the decode replica's arena
    def need(self, prompt_len: int, want: int) -> int:
        if self.fit_mode == "stripe":
            return arena_span(prompt_len, want, self.k, self.gran)
        return prompt_len + want + 8

    def fit(self, g: int, need: int) -> int | None:
        if self.fit_mode != "stripe":
            return 0 if (self.used[g] + need <= self.arena or not self.load(g)) else None
        for lo, hi in self.space[g]:
            if hi - lo >= need:
                return lo
        return None

    def take(self, g: int, base: int, need: int) -> None:
        self.used[g] += need
        if self.fit_mode != "stripe":
            return
        sp = self.space[g]
        for i, (lo, hi) in enumerate(sp):
            if lo == base:
                if hi - lo == need:
                    del sp[i]
                else:
                    sp[i][0] = lo + need
                return
            if lo < base and base + need <= hi:  # (plan 41: a placement inside a range, the backfill's top one)
                sp[i:i + 1] = [[lo, base]] + ([[base + need, hi]] if base + need < hi else [])
                return
        raise AssertionError((g, base, need, sp))

    def release(self, g: int, base: int, need: int) -> None:
        self.used[g] -= need
        if self.fit_mode != "stripe":
            return
        sp = self.space[g]
        sp.append([base, base + need])
        sp.sort()
        merged = [sp[0]]
        for lo, hi in sp[1:]:
            if lo == merged[-1][1]:
                merged[-1][1] = hi
            else:
                merged.append([lo, hi])
        self.space[g] = merged

    # plan 41 (d_admit "backfill", d_arena_fit "stripe"): DecodeScheduler._clears / _no_delay on this model's state
    # (planner-admit's admit3 what-if: predicted_wait and the nodelay placement)
    @staticmethod
    def _merge(space: list) -> list:
        space.sort()
        merged = [space[0]]
        for lo, hi in space[1:]:
            if lo == merged[-1][1]:
                merged[-1][1] = hi
            else:
                merged.append([lo, hi])
        return merged

    def clears(self, g: int, need: int, extra: tuple | None = None) -> float:
        """Output tokens of lockstep progress until group g has a seat and a contiguous range of `need` if nothing else
        were seated there: its requests (decoding, or seated with an import on the way) end in order of their remaining
        output (ties: arena order), each freeing its seat and extent (0: room now; inf: never). extra (remaining, base,
        span): as if that request were seated there too (EASY's no-delay test)."""
        reqs = [(q["want"] - q["out"], q["base"], q["need"]) for q in self.live[g]] + \
               [(q["want"] - q["out"], q["base"], q["need"]) for q in self.imp[g]]
        space = [list(r) for r in self.space[g]]
        if extra is not None:
            rem, b0, nd = extra
            out = []
            for lo, hi in space:
                if lo < b0 + nd and b0 < hi:
                    if lo < b0:
                        out.append([lo, b0])
                    if b0 + nd < hi:
                        out.append([b0 + nd, hi])
                else:
                    out.append([lo, hi])
            space = out
            reqs.append(extra)
        reqs.sort()
        load = len(reqs)
        if load < self.rows and any(hi - lo >= need for lo, hi in space):
            return 0.0
        for rem, base, nd in reqs:
            space = self._merge(space + [[base, base + nd]])
            load -= 1
            if load < self.rows and any(hi - lo >= need for lo, hi in space):
                return float(rem)
        return float("inf")

    def no_delay(self, g: int, hold: int, rem: int, need: int) -> int | None:
        """A placement of a `need`-token request with `rem` tokens to go in the holder's group g (each fitting free
        range's start, then its top) after which the holder's (span `hold`) clearance there is no later, or None."""
        now_w = self.clears(g, hold)
        cands = []
        for lo, hi in self.space[g]:
            if hi - lo >= need:
                cands += [lo] + ([hi - need] if hi - need != lo else [])
        for b0 in cands:
            if self.clears(g, hold, (rem, b0, need)) <= now_w:
                return b0
        return None

    def blocked(self, it: int) -> None:
        """Telemetry: a pass found a request that fits nowhere while a seat was free (once per decode iteration)."""
        if self.blocked_at != it:
            self.blocked_at = it
            self.admit["blocked_iters"] += 1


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
        if pd.p_host_pool_gb:  # (what-if: plan 44's pool-wide budget on the prefill pool, the served option)
            over["host_pool_gb"] = float(pd.p_host_pool_gb)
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
        self.dpool = DecodePool(len(self.replicas), DecodeSched(pd.d_groups, pd.d_seats, int(pd.d_arena_tokens),
                                                                fit=pd.d_arena_fit, k=self.k))
        if pd.d_admit == "backfill" and pd.d_arena_fit != "stripe":
            raise ValueError("d_admit 'backfill' places requests in the stripe arena's free ranges: d_arena_fit 'stripe'")
        self.replicas.append(self.dpool)
        self.arrival_hint: Callable[[], float | None] | None = None  # the harness's next send time (idle bound)
        self.prompt_len: dict[int, int] = {}
        self.want: dict[int, int] = {}
        # calibration 007: each request's stage times (s, the pools' virtual clocks; `request_record`'s "stages"): arr
        # (sent to the prefill pool), adm (admitted there: a DP group, slot and extent), c1 (its first chunk's step
        # starts), pre ("pd_ready"), exp (the router's extent: "pd_export" sent), ev (the prefill pool applies the
        # "pd_export" event), xd ("pd_exported": the slot freed), wr (its record written: TAIL), drd (the decode pool
        # may seat it: "pd_import"), seat ("pd_seated"), imp ("pd_imported": it joins the next fresh iteration), y1
        # (its first token). The router's samples (`pd_stats` "router_ms"): export = xd - exp, written = wr - exp,
        # ready_to_import = imp - pre
        self.stage: dict[int, dict[str, float]] = {}
        self.syn_s = self.syn_c = 0
        self.xfer_s: list[float] = []
        self.p_block_s = self.d_block_s = self.d_busy_s = 0.0
        self.p_busy_s = 0.0  # the prefill pool's stepped seconds (step prices as charged: inflation and scale included)
        self._delta_at = {(r, c): ms for r, c, ms in delta_at(pd.d_step_delta_at)}
        if pd.link_late and not (0.0 < pd.link_late < 1.0 and pd.link_buf and pd.handoff == "runtime"):
            raise ValueError("link_late: a fraction of the step in (0, 1), with link_buf and handoff 'runtime'")
        self._late: dict[int, tuple[float, float]] = {}  # link_late: replica -> (its late read's time, budget ms)
        self.late_stats = dict(reads=0, frames=0, empty=0, refused=0, floor=0)
        self.d_iters = self.d_live_sum = 0
        self.d_rows_hist: dict[int, int] = {}
        self.dec_rows_ctx: dict[str, list] = {}  # "BxC" -> [iterations, ms]: j75's final_state decode_ms_by_rows_ctx
        self._delta: dict[tuple[int, int], float] = {}
        self._d_done: list[int] = []
        rows_table = getattr(self.cost_model, "verify_rows_table", None)
        self._row_tables = set(rows_table()) if callable(rows_table) else set()
        if pd.handoff not in ("latency", "runtime"):
            raise ValueError(f"handoff {pd.handoff!r}: 'latency' | 'runtime'")
        self.runtime = pd.handoff == "runtime"
        if self.runtime:  # calibration 006: the runtime's hand-off (RUNTIME_HANDOFF)
            rt = RUNTIME_HANDOFF
            for r in self.replicas[:self.n_prefill]:
                PrefillOnlyScheduler.bind(r.sched, pending=(lambda r=r: any(self.exports[r.replica_id]))
                                          if pd.p_active_exports else None)
            self.arenas = [FirstFitArena(int(pd.rt_arena_gb * 2 ** 30)) for _ in range(int(rt["arenas"]))]
            self.backlog: list[deque] = [deque() for _ in range(int(rt["arenas"]))]
            self.exports = {r.replica_id: [deque() for _ in range(r.sched.dp)] for r in self.replicas[:self.n_prefill]}
            self.ho: dict[int, dict] = {}
            self.copy_busy: dict[tuple[int, int], float] = {}  # (replica, group) -> its helper threads' busy-until
            self.p_by_id = {r.replica_id: r for r in self.replicas[:self.n_prefill]}
            if pd.rt_export_mode not in ("paced", "threaded"):
                raise ValueError(f"rt_export_mode {pd.rt_export_mode!r}: 'paced' | 'threaded'")
            self.ho_stats: dict[str, Any] = dict(export_s=[], ready_to_import_s=[], backlog_s=[], backpressure=0,
                                                 early_finish=0, join_drains=0, idle_pumps_p=0, idle_pumps_d=0,
                                                 p_steps_export=[])
            self._joined = False
            self.plink: deque = deque()  # link_buf: the prefill leader's link, [bytes left, kind, payload]
            self.dlink: deque = deque()  # link_buf: the decode leader's link, [bytes left, t sent, request]
            self.dpool.sched.link = self.dlink

    # ----------------------------------------------------------------------------------------------------- routing
    def route_targets(self) -> list:
        return self.replicas[:self.n_prefill]

    def submit(self, rid, prompt_ids, max_tokens, arrive_s, *, safe=None, salt=None, session_id=None, replica=None):
        """Every request enters the prefill pool with max_tokens 1 (its output is the decode pool's)."""
        self.want[rid] = int(max_tokens)
        self.prompt_len[rid] = len(prompt_ids)
        self.stage[rid] = {"arr": float(arrive_s)}
        if replica is None or replica >= self.n_prefill:
            replica = min(self.replicas[:self.n_prefill], key=lambda r: (r.load, r.replica_id)).replica_id
        if self.runtime and self.pd.link_buf:  # (what-if: a busy prefill leader takes it at its exchanges)
            r = self.replicas[replica]
            if self.plink or self._p_busy(r):  # (an idle leader takes it at once)
                self.plink.append([self.pd.link_hdr + self.pd.link_bpt * len(prompt_ids), "add",
                                   (rid, prompt_ids, dict(safe=safe, salt=salt, replica=replica)), float(arrive_s)])
                return replica
        return super().submit(rid, prompt_ids, 1, arrive_s, safe=safe, salt=salt, session_id=None, replica=replica)

    @staticmethod
    def _p_busy(r) -> bool:
        return any(s.pos < s.pre for grp in r.sched.groups for s in grp)

    def _p_link(self, r, everything: bool) -> None:
        """link_buf (what-if): the prefill leader's exchange at this step's end (or an idle leader: everything)."""
        cap = float("inf") if everything else float(self.pd.link_buf)
        now = r.clock.now_s
        while self.plink and cap > 0:
            m = self.plink[0]
            take = min(cap, m[0])
            m[0] -= take
            cap -= take
            if m[0] > 1e-9:
                break
            self.plink.popleft()
            if m[1] == "add":
                rid, ids, kw = m[2]
                super().submit(rid, ids, 1, now, session_id=None, **kw)
            else:
                m[2]["delivered"] = True

    def _p_link_late(self, r) -> None:
        """link_late (what-if, plan 42 step 3): the late exchange of the prefill step that just ended on r, applied
        after its collect (now): every frame that arrived by the late read, in order, if reading them all fits the
        read's budget (`PDConfig.link_late`); otherwise none (they wait for the next step's exchange)."""
        late = self._late.pop(r.replica_id, None)
        if late is None:
            return
        t_read, budget_ms = late
        n, nbytes = 0, 0.0
        for m in self.plink:
            if m[3] > t_read + 1e-12:
                break
            n += 1
            nbytes += m[0]
        if not n:
            self.late_stats["empty"] += 1
            return
        if LATE_COST_MS + LATE_NS_PER_BYTE * nbytes * 1e-6 > budget_ms or nbytes > self.pd.link_buf:
            self.late_stats["refused"] += 1
            return
        self.late_stats["reads"] += 1
        self.late_stats["frames"] += n
        now = r.clock.now_s
        for _ in range(n):
            m = self.plink.popleft()
            if m[1] == "add":
                rid, ids, kw = m[2]
                super().submit(rid, ids, 1, now, session_id=None, **kw)
            else:
                m[2]["delivered"] = True

    def _drain_admit_log(self, r) -> None:
        for rid, _cached, _g in r.sched.admit_log:
            st = self.stage.get(rid)
            if st is not None and "adm" not in st:
                st["adm"] = max(r.clock.now_s, st["arr"])
        super()._drain_admit_log(r)

    def _mark(self, rid: int, key: str, t: float) -> None:
        st = self.stage.get(rid)
        if st is not None and key not in st:
            st[key] = float(t)

    def request_record(self, rid: int) -> dict[str, Any]:
        rec = super().request_record(rid)
        rec["stages"] = dict(self.stage.get(rid, {}))
        return rec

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

    # ------------------------------------------------------------------------------- calibration 006: the runtime
    def _p_group_arena(self, r, g: int) -> int:
        tbl = RUNTIME_HANDOFF["p_group_arena"]
        return tbl[g] % len(self.arenas) if r.sched.dp == len(tbl) else 0

    def _ready(self, r, s, now: float) -> None:
        """A prefilled request ("pd_ready"): its hand-off record waits for an extent in its arena (FIFO)."""
        n = int(s.pre)
        pages = rank_pages(n)
        per_rank = pages * PAGE_BYTES_RANK + KDA_BYTES_RANK
        h = dict(rid=s.rid, rep=r.replica_id, group=s.group, n=n, pages=pages, bytes=TP_RANKS * per_rank,
                 arena=self._p_group_arena(r, s.group), t_ready=now, t_export=None, t_wait=None,
                 exp_s=per_rank / self.pd.out_bps_rank, imp_s=per_rank / self.pd.in_bps_rank,
                 pieces=-(-pages // self.pd.rt_export_pages) + self.pd.rt_export_extra)
        h["left"] = h["pieces"]
        self.ho[s.rid] = h
        self._mark(s.rid, "pre", now)
        bl = self.backlog[h["arena"]]
        bl.append(h)
        self._route(now)  # (the router takes each "pd_ready" in turn: _try_export)
        if h["t_export"] is None:  # (its _wait: an earlier one waits, or no run holds it)
            h["t_wait"] = now
            self.ho_stats["backpressure"] += 1

    def _route(self, now: float) -> None:
        """The router's extents, FIFO per arena: each head that fits gets its extent and its export starts."""
        for k, bl in enumerate(self.backlog):
            while bl:
                at = self.arenas[k].alloc(bl[0]["bytes"])
                if at is None:
                    break
                h = bl.popleft()
                h["at"] = at
                if h["t_wait"] is not None:
                    self.ho_stats["backlog_s"].append(now - h["t_wait"])
                h["t_export"] = now
                self._mark(h["rid"], "exp", now)
                self.exports[h["rep"]][h["group"]].append(h)
                if self.pd.link_buf:  # (what-if: its "pd_export" frame behind the link's backlog)
                    h["deferred"], h["delivered"] = True, False
                    self.plink.append([self.pd.link_hdr, "pd_export", h, now])
                elif self.pd.rt_export_start == "pump":
                    h["deferred"] = True  # (its "pd_export" event lands at the pool's next pump: calibration 007)
                elif self.pd.rt_export_mode == "threaded":
                    self._start_threaded(h, now)

    def _start_threaded(self, h: dict, now: float) -> None:
        """rt_export_mode "threaded": the record's copies on its group's helper threads (serialized per group)."""
        pd = self.pd
        per_rank = h["bytes"] / TP_RANKS
        rate = pd.out_bps_rank * pd.rt_export_rate_scale
        key = (h["rep"], h["group"])
        t0 = max(now, self.copy_busy.get(key, 0.0))
        dur = per_rank / rate
        if pd.rt_export_pair:  # groups 0-1 and 2-3 share their two PCIe switches (pd_roles.SWITCH_PAIRS)
            tp_ = self.copy_busy.get((h["rep"], h["group"] ^ 1), 0.0)
            if tp_ > t0:
                dur = 2 * dur if dur * 2 <= tp_ - t0 else (tp_ - t0) / 2 + dur
        h["t_copy0"] = t0
        h["t_copy_done"] = t0 + dur
        self._mark(h["rid"], "ev", now)
        self._mark(h["rid"], "wr", h["t_copy_done"])
        self.copy_busy[key] = h["t_copy_done"]
        h["waves"] = max(1, -(-int(per_rank) // int(pd.rt_export_budget_gb * 2 ** 30)))
        h["pumps"] = 0
        h["need_pumps"] = h["waves"] + pd.rt_export_lag_steps
        h["slot_freed"] = False
        if pd.rt_export_slot == "launch" and h["waves"] == 1:
            r = self.p_by_id[h["rep"]]
            r.sched.handed_off(h["rid"])
            r.active_rids.discard(h["rid"])
            h["slot_freed"] = True
            self._mark(h["rid"], "xd", now)

    def _pump_threaded(self, r, in_flight: bool) -> None:
        qs = self.exports[r.replica_id]
        for q in qs:  # rt_export_start "pump": the events that reached the pool start now
            for h in q:
                if h.get("deferred") and h.get("delivered", True):
                    h["deferred"] = False
                    self._start_threaded(h, r.clock.now_s)
                    h["pumps"] = -1  # (this pump launched it)
        if not in_flight:  # nothing in flight: the pool's loop spins on its pumps while the helper threads copy
            self.ho_stats["idle_pumps_p"] += 1
            now = r.clock.now_s
            pend = [h["t_copy_done"] for q in qs for h in q if "t_copy_done" in h]
            bounds = [t for t in pend + [self.dpool.clock.now_s if not self.dpool.sched.idle() else None,
                                         self.arrival_hint() if self.arrival_hint is not None else None]
                      if t is not None and t > now + 1e-9]
            r.clock.advance_to(min(bounds) if bounds else now + 1e-3)
        now = r.clock.now_s
        for q in qs:
            for h in list(q):
                if h.get("deferred"):  # (link what-if: its "pd_export" frame has not reached the pool yet)
                    continue
                h["pumps"] += 1
                if now >= h["t_copy_done"] - 1e-12 and (not in_flight or h["pumps"] >= h["need_pumps"]):
                    q.remove(h)
                    self._exported(r, h, now)

    def _pump_exports(self, r, in_flight: bool) -> None:
        """RankXfer.pump on the prefill pool: one piece of each group's head export (a step in flight), else every
        piece left, which runs on the pool's clock (the group's exports in order; the groups at once)."""
        if self.pd.rt_export_mode == "threaded":
            return self._pump_threaded(r, in_flight)
        qs = self.exports[r.replica_id]
        if in_flight and not self.pd.rt_export_paced:  # (what-if: no pacing, each export whole under the next step)
            in_flight = False
        if not in_flight:
            for q in qs:  # (an idle pool applies its "pd_export" events at once)
                for h in q:
                    if h.get("delivered", True):
                        h.pop("deferred", None)
            self.ho_stats["idle_pumps_p"] += 1
            r.clock.advance_ms(1e3 * max((sum(h["exp_s"] * h["left"] / h["pieces"] for h in q) for q in qs), default=0.0))
        now = r.clock.now_s
        for q in qs:
            while q:
                h = q[0]
                if h.get("deferred"):  # (rt_export_start "pump": its event lands at this step's end, its pieces
                    break  # from the next step on; nothing queued ahead of it moves meanwhile)
                h["left"] -= 1
                if h["left"] <= 0:
                    q.popleft()
                    self._exported(r, h, now)
                if in_flight:
                    break
        for q in qs:
            for h in q:
                if h.get("deferred") and h.get("delivered", True):
                    del h["deferred"]
                    self._mark(h["rid"], "ev", now)

    def _exported(self, r, h: dict, now: float) -> None:
        """Export done ("pd_export_done"): the slot is freed on the prefill pool and the request queues on the decode
        pool; the export's exposed device time is the prefill pool's (calibration 005's j54 overlap terms)."""
        pd, rid = self.pd, h["rid"]
        if not h.get("slot_freed"):
            r.sched.handed_off(rid)
            r.active_rids.discard(rid)
        p_kda = pd.exposed_kda_ms if pd.p_exposed_kda_ms is None else pd.p_exposed_kda_ms
        if pd.p_exposed_ms_per_page or p_kda:
            ms = h["pages"] * pd.p_exposed_ms_per_page + p_kda
            r.clock.advance_ms(ms)
            self.p_block_s += ms / 1e3
        self.ho_stats["export_s"].append(now - h["t_export"])
        ds = self.dpool.sched
        ds.seq += 1
        t_rd = now
        if pd.rt_export_mode == "threaded" and pd.rt_import_trigger == "written":
            t_rd = min(now, max(h["t_copy_done"], h["t_export"]) + 0.002)  # (the router's 2 ms poll of the counters)
        q = dict(rid=rid, ctx=self.prompt_len[rid], out=0, want=self.want[rid], imp_s=h["imp_s"], t_ready=t_rd, h=h)
        if self.pd.link_buf and (self.dlink or ds.n_live() or any(ds.imp)):  # (what-if: the decode leader's link)
            self.dlink.append([self.pd.link_hdr + self.pd.link_bpt * self.prompt_len[rid], t_rd, q])
        else:
            heapq.heappush(ds.ready, (t_rd, ds.seq, q))
        self._mark(rid, "ev", h["t_export"])  # (rt_export_start "route": the event at the extent)
        self._mark(rid, "xd", now)  # (paced, or a multi-wave threaded record: its last piece / wave)
        self._mark(rid, "wr", t_rd)
        self._mark(rid, "drd", t_rd)
        self.xfer_s.append(now - h["t_ready"])
        self.dpool.active_rids.add(rid)

    def _p_wait(self, r) -> None:
        """A prefill replica with no chunk to run and no export to move (its prefilled requests wait for extents, its
        queue for slots): on to the decode pool's clock or the next send, at least 1 ms."""
        now = r.clock.now_s
        bounds = [t for t in (self.dpool.clock.now_s if not self.dpool.sched.idle() else None,
                              self.arrival_hint() if self.arrival_hint is not None else None)
                  if t is not None and t > now + 1e-9]
        r.clock.advance_to(min(bounds) if bounds else now + 1e-3)

    def _step_prefill_runtime(self, r) -> list[int]:
        sched = r.sched
        if self.pd.link_late:  # (what-if: the last step's late exchange, applied after its collect: now)
            self._p_link_late(r)
        if self.pd.p_pick == "srf":
            self._pick_shortest(r)
        if self.pd.link_buf and self.plink and not self._p_busy(r):  # (an idle leader takes every frame)
            self._p_link(r, everything=True)
            if self.pd.p_pick == "srf":
                self._pick_shortest(r)
        plan = sched.plan()
        if plan is None:
            if any(self.exports[r.replica_id]):
                self._pump_exports(r, in_flight=False)
            else:
                self._p_wait(r)
            self._route(r.clock.now_s)
            if self.pd.link_buf and self.plink:
                self._p_link(r, everything=True)
            return []
        for s in plan.seqs:
            if s is not None:
                self._mark(s.rid, "c1", r.clock.now_s)
        summary = summarize_plan(plan, dp=self.ecfg.dp, mtp_k=self.mtp_k, pipelined=False)
        cost = self.cost_model.price_step(summary)
        step_ms = cost.total_ms * (1.0 + self.pd.p_inflation) * self.pd.p_step_scale
        if self.pd.rt_export_mode == "threaded":  # plan 31: steps carrying export copies (j80 / j86)
            t = r.clock.now_s
            n = len({h["group"] for q in self.exports[r.replica_id] for h in q
                     if h.get("t_copy0") is not None and h["t_copy0"] <= t + 1e-9 and h["t_copy_done"] > t + 1e-9})
            self.ho_stats["p_steps_export"].append((round(t, 3), n))
            if n == 1:
                step_ms = step_ms * (1.0 + self.pd.p_export_infl_one) + self.pd.p_export_add_one_ms
            elif n >= 2:
                step_ms = step_ms * (1.0 + self.pd.p_export_infl_multi) + self.pd.p_export_add_multi_ms
        t_launch = r.clock.now_s
        r.clock.advance_ms(step_ms)
        self.p_busy_s += step_ms / 1e3
        if self.pd.link_late:  # (what-if: this step's late read, at launch + link_late x the step, if it runs one)
            if step_ms >= LATE_FLOOR_MS:
                self._late[r.replica_id] = (t_launch + self.pd.link_late * step_ms / 1e3,
                                            (1.0 - self.pd.link_late) * step_ms - LATE_GUARD_MS)
            else:
                self.late_stats["floor"] += 1
        r.last_step_kind = plan.kind
        self.last_summary, self.last_cost = summary, cost
        self.total_steps += 1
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
        emitted = sched.apply_tokens(plan, [1009] * sched.dp)
        self._drain_admit_log(r)
        now = r.clock.now_s
        finished: list[int] = []
        for rid, _tok, fin in emitted:  # (a prompt of < 3 tokens: its prefill head emits y1 on the prefill pool)
            if fin is not None:
                r.active_rids.discard(rid)
                self._first(rid, now)
                self._emit(rid, now, 1)
                self._finish(rid, now)
                finished.append(rid)
        if self.pd.link_buf and self.plink:  # (what-if: the frames this step's exchange took)
            self._p_link(r, everything=False)
        self._pump_exports(r, in_flight=True)  # (the pieces of the exports begun before this step ran under it)
        for s in sched.take_prefilled():
            if s.rid in self.prompt_len and not s.done:
                self._ready(r, s, now)
        self._route(now)
        if self.pd.link_buf and self.plink and not self._p_busy(r):  # (nothing left to prefill: the leader idles)
            self._p_link(r, everything=True)
        return finished

    def step_replica(self, r) -> list[int]:
        if r is self.dpool:
            return self.step_decode()
        if self.runtime:
            return self._step_prefill_runtime(r)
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
        self.p_busy_s += step_ms / 1e3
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
        self._mark(rid, "y1", now)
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
    def _admit_d_runtime(self) -> None:
        """DecodeScheduler's decode-only admission (0c843099): the least-loaded group with a seat (live + importing <
        d_seats) and arena room, on a tie a group on the prefill group's node; the seat's import then runs one piece
        per iteration (`_pump_imports`). Which queued request goes next is `d_admit`'s: "fifo" (a head that fits
        nowhere holds the queue), "backfill" (plan 41: the oldest request that fits nowhere while a seat is free
        reserves the group that clears first for it, `DecodeSched.clears`; the others are seated in any other group
        they fit, in the reserved one only at a placement that does not move that clearance later, `no_delay`; the
        holder as soon as it fits anywhere) or "skip" (what-if)."""
        d, ds, pd = self.dpool, self.dpool.sched, self.pd
        now = d.clock.now_s
        while ds.ready and ds.ready[0][0] <= now + 1e-12:
            q = heapq.heappop(ds.ready)[2]
            q["it_q"] = self.d_iters  # (telemetry: the queue wait in iterations)
            ds.queue.append(q)
        d_kda = pd.exposed_kda_ms if pd.d_exposed_kda_ms is None else pd.d_exposed_kda_ms
        rt = RUNTIME_HANDOFF
        if pd.d_admit not in ("fifo", "skip", "backfill"):
            raise ValueError(f"d_admit {pd.d_admit!r}: 'fifo' | 'backfill' | 'skip'")
        backfill = pd.d_admit == "backfill"
        skipped: list = []
        while ds.queue:
            q = ds.queue[0]
            need = ds.need(q["ctx"], q["want"])  # (d_arena_fit "stripe": the arena_span of whole stripes)
            seats = [g for g in range(ds.dp) if ds.load(g) < ds.rows]
            fits = {g: ds.fit(g, need) for g in seats}
            r = ds.resv
            if backfill and r is not None and r[0] != q["rid"] and fits.get(r[1]) is not None:  # the holder's group
                fits[r[1]] = ds.no_delay(r[1], r[2], q["want"] - q["out"] + self._d_margin(q), need)
            room = [g for g in seats if fits[g] is not None]
            if not room:
                if seats:
                    ds.fit_waits += 1
                    ds.blocked(self.d_iters)
                if pd.d_admit == "skip" and seats:  # (what-if: the next one that fits goes ahead)
                    skipped.append(ds.queue.popleft())
                    continue
                if backfill and seats:
                    if ds.resv is None:  # the oldest request that fits nowhere reserves the group that clears first
                        g = min(range(ds.dp), key=lambda g: (ds.clears(g, need), ds.load(g), g))
                        ds.resv = (q["rid"], g, need, self.d_iters, now)
                        ds.admit["resv"] += 1
                    skipped.append(ds.queue.popleft())
                    continue
                break
            h = q["h"]
            node = rt["p_group_node"][h["group"]] if h["group"] < len(rt["p_group_node"]) else None
            near = {g for g in range(ds.dp) if g < len(rt["d_group_node"]) and rt["d_group_node"][g] == node}
            g = min(room, key=lambda g: (ds.load(g), g not in near, g))
            if ds.resv is not None and ds.resv[0] == q["rid"]:  # the holder: seated as soon as it fits anywhere
                ds.admit["resv_kept"] += g == ds.resv[1]
                ds.waits["holder_wait_iters"].append(self.d_iters - ds.resv[3])
                ds.waits["holder_wait_s"].append(now - ds.resv[4])
                ds.resv = None
            elif skipped:  # seated past an older request that fits nowhere
                ds.admit["bypass"] += 1
                ds.admit["bypass_resv"] += ds.resv is not None and g == ds.resv[1]
            ds.queue.popleft()
            ds.wait_s += now - q["t_ready"]
            ds.waits["queue_wait_iters"].append(self.d_iters - q.get("it_q", self.d_iters))
            ds.waits["queue_wait_s"].append(now - q["t_ready"])
            self._mark(q["rid"], "seat", now)
            if pd.d_exposed_ms_per_page or d_kda:
                ms = h["pages"] * pd.d_exposed_ms_per_page + d_kda
                d.clock.advance_ms(ms)
                self.d_block_s += ms / 1e3
                now = d.clock.now_s
            q["need"], q["base"] = need, fits[g]
            q["pieces"] = q["left"] = -(-h["pages"] // pd.rt_import_pages) + pd.rt_import_extra
            ds.take(g, q["base"], need)
            ds.imp[g].append(q)
        if skipped:  # (the skipped heads keep their places, ahead of the rest)
            ds.queue.extendleft(reversed(skipped))

    def _d_margin(self, q: dict) -> int:
        """Plan 41: DecodeScheduler._margin, the tokens the others commit while q's streamed import runs (its pieces x
        (k + 1)); 0 without d_backfill_margin."""
        if not self.pd.d_backfill_margin:
            return 0
        return (-(-q["h"]["pages"] // self.pd.rt_import_pages) + self.pd.rt_import_extra) * (self.k + 1)

    def _pump_imports(self, in_flight: bool) -> None:
        """RankXfer.pump on the decode pool: one piece of each group's head import per iteration in flight, else every
        piece left (on the pool's clock: each group's imports in order, the groups at once). A finished import joins
        the next iteration (its first row: the prompt-tail pair) and frees its extent."""
        d, ds = self.dpool, self.dpool.sched
        if not in_flight:
            self.ho_stats["idle_pumps_d"] += 1
            d.clock.advance_ms(1e3 * max((sum(q["imp_s"] * q["left"] / q["pieces"] for q in qi) for qi in ds.imp),
                                         default=0.0))
        now = d.clock.now_s
        for g, qi in enumerate(ds.imp):
            while qi:
                q = qi[0]
                q["left"] -= 1
                if q["left"] <= 0:
                    qi.popleft()
                    q["tail"] = True
                    ds.live[g].append(q)
                    self._joined = True
                    h = q["h"]
                    self.arenas[h["arena"]].free(h["at"], h["bytes"])
                    self._mark(q["rid"], "imp", now)
                    self.ho_stats["ready_to_import_s"].append(now - h["t_ready"])
                    self._route(now)
                if in_flight:
                    break

    def _admit_d(self) -> None:
        if self.runtime:
            return self._admit_d_runtime()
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
        ds.release(g, q.get("base", 0), q["need"])
        self.dpool.active_rids.discard(q["rid"])
        self._finish(q["rid"], now)
        self._d_done.append(q["rid"])

    def _v16(self, n_rows: int, ctxs: list[int], shape_c: int, groups_busy: int, pipelined: bool = True) -> StepCost:
        s = StepSummary(step_kind="verify", groups_total=4, groups_busy=min(4, groups_busy), decode_rows=min(n_rows, 64),
                        decode_seqs=min(n_rows // 4, 16), verify_blocks=min(n_rows // 4, 16), draft_tokens=3,
                        max_context=max(ctxs), mean_context=int(sum(ctxs) / len(ctxs)),
                        extra={"shape_b": 16, "shape_c": shape_c, "pipelined": pipelined})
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

    def price_iteration(self, live: list[dict], ctxs: list[int], shape_c: int, busy: int, rows: int,
                        pipelined: bool = True) -> StepCost:
        """One decode-pool iteration; pipelined False: a fresh launch after a drain (the synchronous host gap)."""
        n = len(live)
        if rows == 16:
            return self._v16(4 * n, ctxs, shape_c, busy, pipelined)
        if rows in self._row_tables:
            return self.cost_model.price_step(StepSummary(
                step_kind="verify", groups_total=4, groups_busy=min(4, busy), decode_rows=(self.k + 1) * n,
                decode_seqs=n, verify_blocks=n, draft_tokens=self.k, max_context=max(ctxs),
                mean_context=int(sum(ctxs) / n), extra={"shape_b": rows, "shape_c": shape_c, "pipelined": pipelined}))
        c16 = self._v16(min(4 * n, 64), ctxs, shape_c, busy, pipelined)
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

    def _d_link(self, t_from: float, everything: bool) -> None:
        """link_buf (what-if): the decode leader's exchange (frames sent by t_from), or an idle leader: everything."""
        ds, now = self.dpool.sched, self.dpool.clock.now_s
        cap = float("inf") if everything else float(self.pd.link_buf)
        while self.dlink and cap > 0 and (everything or self.dlink[0][1] <= t_from + 1e-12):
            m = self.dlink[0]
            take = min(cap, m[0])
            m[0] -= take
            cap -= take
            if m[0] > 1e-9:
                break
            self.dlink.popleft()
            ds.seq += 1
            heapq.heappush(ds.ready, (max(now, m[1]), ds.seq, m[2]))

    def step_decode(self) -> list[int]:
        d, ds = self.dpool, self.dpool.sched
        self._d_done = []
        if self.pd.link_buf and self.dlink and not ds.n_live() and not any(ds.imp):  # (an idle leader)
            self._d_link(d.clock.now_s, everything=True)
        self._admit_d()
        if not ds.n_live():
            if self.runtime and any(ds.imp):  # nothing in flight: the imports run whole
                self._pump_imports(in_flight=False)
                self._admit_d()
                return list(self._d_done)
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
        sync = self.runtime and self.pd.d_join_sync and self._joined  # a join drained the pipeline: a fresh launch
        if sync:
            self.ho_stats["join_drains"] += 1
        self._joined = False
        cost = self.price_iteration(live, ctxs, shape_c, busy, rows, pipelined=not sync)
        step_ms = cost.total_ms * (1.0 + self.pd.d_inflation) if self.pd.d_inflation else cost.total_ms
        step_ms *= self.pd.d_step_scale
        step_ms = max(1.0, step_ms + self.pd.d_step_delta_ms
                      + (self.pd.d_step_delta16_ms if rows == 16 else self.pd.d_step_delta24_ms if rows == 24 else 0.0)
                      + self._delta_at.get((rows, shape_c), 0.0))
        d.clock.advance_ms(step_ms)
        now = d.clock.now_s
        row = f"verify{rows} x{shape_c}"
        self.verify_steps += 1
        self.decode_device_s += cost.device_ms / 1e3
        self.host_gap_s += cost.host_ms / 1e3
        self.d_busy_s += step_ms / 1e3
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
        dr = self.dec_rows_ctx.setdefault(f"{rows}x{shape_c}", [0, 0.0])
        dr[0] += 1
        dr[1] += step_ms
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
                    if self.runtime and tail:
                        self.ho_stats["early_finish"] += 1
                    self._finish_d(g, q, now)
        if self.runtime:
            if self.pd.link_buf and self.dlink:  # (what-if: the frames this iteration's exchange took)
                self._d_link(t0, everything=False)
            self._pump_imports(in_flight=True)  # (the seats' pieces ran under this iteration)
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
            "d_ms_by_rows_ctx": {k: v[1] / v[0] for k, v in sorted(self.dec_rows_ctx.items()) if v[0]},
            "d_rows_ctx_hist": {k: v[0] for k, v in sorted(self.dec_rows_ctx.items())},
            "d_join_sync": self.pd.d_join_sync,
            "d_busy_s": self.d_busy_s,
            "p_busy_s": self.p_busy_s,
            **({"link_late": dict(self.late_stats)} if self.pd.link_late else {}),
            "p_block_s": self.p_block_s,
            "d_block_s": self.d_block_s,
            "handoffs": len(xs),
            "xfer_s_p50": xs[len(xs) // 2] if xs else None,
            "xfer_s_p90": _percentile(xs, 90.0) if xs else None,
            "xfer_s_max": xs[-1] if xs else None,
            "d_queue_wait_s": ds.wait_s,
            "d_arena_fit": ds.fit_mode,
            "d_fit_waits": ds.fit_waits,
            # plan 41: the decode-only admission's telemetry as the service's /state replicas[].admit (whole run)
            "d_admit": dict(rule=self.pd.d_admit, **ds.admit, **{k: _pcts(v) for k, v in ds.waits.items()}),
            "d_spec_al": ds.stats.spec_committed_tokens / ds.stats.spec_verify_steps if ds.stats.spec_verify_steps else 0.0,
            **(self._runtime_stats() if self.runtime else {}),
        }

    def _runtime_stats(self) -> dict[str, Any]:
        """Calibration 006: the router's samples as j75's final_state reports them (s; whole run, warm-up included)."""
        st = self.ho_stats

        def pcts(xs):
            xs = sorted(xs)
            return dict(n=len(xs), p50=xs[len(xs) // 2], p90=xs[min(len(xs) - 1, int(0.9 * len(xs)))], max=xs[-1]) \
                if xs else dict(n=0)

        rt: dict[str, list] = {"export_ms": [], "written_ms": [], "ready_to_import_ms": []}
        for g in self.stage.values():  # calibration 007: the router's samples as the runtime defines them (ms)
            if "exp" in g and "xd" in g:
                rt["export_ms"].append(1e3 * (g["xd"] - g["exp"]))
            if "exp" in g and "wr" in g:
                rt["written_ms"].append(1e3 * (g["wr"] - g["exp"]))
            if "pre" in g and "imp" in g:
                rt["ready_to_import_ms"].append(1e3 * (g["imp"] - g["pre"]))
        return {"handoff": "runtime", "router_ms": {k: pcts(v) for k, v in rt.items()},
                "export_s": pcts(st["export_s"]), "ready_to_import_s": pcts(st["ready_to_import_s"]),
                "backlog_s": pcts(st["backlog_s"]), "backpressure": st["backpressure"],
                "early_finish": st["early_finish"], "join_drains": st["join_drains"],
                "idle_pumps_p": st["idle_pumps_p"], "idle_pumps_d": st["idle_pumps_d"],
                "p_steps_export": st.get("p_steps_export", [])}
