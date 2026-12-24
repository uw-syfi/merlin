"""Discrete-event virtual-clock serving simulator for DeepSeek-V4.1-Flash (colocated & 8P:8D P/D).

Models:
  - Block-level prefix cache (HBM arena + host DRAM tier, LRU eviction).
  - CED asymmetric prefill (20 encoder layers) + 128-token SWA Bounded Replay on cache hit / hand-off.
  - Both colocated (`1x8_colo`, `1x16_colo`) and disaggregated (`8P:8D`) serving on `trn2.48xlarge`.
  - DSpark semi-autoregressive speculative verification (block_size=5, configurable AL).
  - Closed-loop multi-turn AgentX traces (`after_rid` + `think_s`).
"""

from __future__ import annotations

import math
import random
import statistics
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Literal

from merlin.sim.runner import VirtualClock
from merlin.sim.schema import StepSummary

from ..config import DeepSeekV41Config, Trn2Spec, compute_memory_budget
from .cost_model import DeepSeekV41CostConfig, DeepSeekV41CostModel

DeploymentMode = Literal["8p8d", "1x8_colo", "1x16_colo"]

BLOCK_TOKENS = 64


@dataclass(frozen=True)
class TraceEvent:
    """Single request arrival in a closed-loop multi-turn workload."""

    rid: int
    arrive_s: float
    prompt_blocks: tuple[int, ...]  # 64-token block hashes (exact prefix matching in O(blocks))
    prompt_tokens: int
    max_tokens: int
    after_rid: int | None = None
    think_s: float = 0.0


def build_synthetic_trace(
    name: str,
    *,
    concurrency: int | None = None,
    turns_per_lane: int = 6,
    seed: int = 42,
) -> list[TraceEvent]:
    """Generate deterministic multi-turn AgentX-like workloads with realistic ~92-95% prefix sharing."""
    rng = random.Random(seed)
    events: list[TraceEvent] = []
    rid = 1

    if name == "single-long":
        n_blocks = 1024  # 64k tokens
        base = tuple(rng.randrange(1, 1 << 30) for _ in range(n_blocks))
        events.append(TraceEvent(rid=1, arrive_s=0.0, prompt_blocks=base, prompt_tokens=n_blocks * BLOCK_TOKENS, max_tokens=256))
        ext = base + tuple(rng.randrange(1, 1 << 30) for _ in range(32))  # +2k new tokens
        events.append(
            TraceEvent(
                rid=2,
                arrive_s=0.0,
                prompt_blocks=ext,
                prompt_tokens=len(ext) * BLOCK_TOKENS,
                max_tokens=256,
                after_rid=1,
                think_s=0.5,
            )
        )
        return events

    # Preset concurrency defaults
    preset_c = {
        "agentx-mini": 8,
        "agentx-c1": 1,
        "agentx-c4": 4,
        "agentx-c8": 8,
        "agentx-c16": 16,
        "agentx-c32": 32,
        "agentx-c64": 64,
        "agentx-c128": 128,
    }
    if name not in preset_c and concurrency is None:
        raise ValueError(f"Unknown trace preset {name!r}. Choose from {sorted(preset_c)} or 'single-long'.")
    c_lanes = concurrency if concurrency is not None else preset_c[name]
    if name == "agentx-mini":
        turns_per_lane = min(turns_per_lane, 4)

    # AgentX-like prompt distribution (median ~140k, heavy tail up to ~512k, ~93-95% prefix hit on follow-ups).
    shared_sys = tuple(rng.randrange(1, 1 << 30) for _ in range(64))  # 4k shared system prompt
    init_choices = (
        [512, 1024, 1536, 2048] if name == "agentx-mini"
        else [512, 1024, 1536, 2048, 3072, 4096, 6144, 8192]
    )
    delta_choices = [16, 32, 48, 64, 96, 128]  # 1k - 8k new tokens per turn
    out_choices = [160, 256, 384, 512, 768]

    for lane in range(c_lanes):
        init_blocks = rng.choice(init_choices)
        history = list(shared_sys) + [rng.randrange(1, 1 << 30) for _ in range(max(0, init_blocks - len(shared_sys)))]
        prev_rid: int | None = None
        for turn in range(turns_per_lane):
            out_len = rng.choice(out_choices)
            events.append(
                TraceEvent(
                    rid=rid,
                    arrive_s=(lane * 0.25) if turn == 0 else 0.0,
                    prompt_blocks=tuple(history),
                    prompt_tokens=len(history) * BLOCK_TOKENS,
                    max_tokens=out_len,
                    after_rid=prev_rid,
                    think_s=0.0 if turn == 0 else rng.uniform(1.0, 5.0),
                )
            )
            prev_rid = rid
            rid += 1
            delta = rng.choice(delta_choices)
            history.extend(rng.randrange(1, 1 << 30) for _ in range(delta))
    return events


class PrefixCache:
    """Two-tier (HBM + Host DRAM) block-level prefix cache with LRU eviction."""

    def __init__(self, hbm_capacity_tokens: int, host_capacity_tokens: int, page_tokens: int = 16_384) -> None:
        self.hbm_cap_blocks = max(1, hbm_capacity_tokens // BLOCK_TOKENS)
        self.host_cap_blocks = max(0, host_capacity_tokens // BLOCK_TOKENS)
        self.page_blocks = max(1, page_tokens // BLOCK_TOKENS)
        # Map prefix_key -> block_count stored (LRU ordered)
        self._hbm: OrderedDict[tuple[int, int], None] = OrderedDict()
        self._host: OrderedDict[tuple[int, int], None] = OrderedDict()
        self.hbm_hits_tokens = 0
        self.host_hits_tokens = 0
        self.host_fills_pages = 0
        self.host_spills_pages = 0

    def lookup_and_insert(self, blocks: tuple[int, ...]) -> tuple[int, int, int]:
        """Match longest cached prefix, promote host hits to HBM, and insert remaining blocks.

        Returns: `(cached_tokens, host_fill_pages, host_spill_pages)`.
        """
        n = len(blocks)
        hbm_matched = 0
        host_matched = 0
        running_hash = 0x9E3779B97F4A7C15
        keys: list[tuple[int, int]] = []
        for idx, blk in enumerate(blocks):
            running_hash = ((running_hash * 0xBF58476D1CE4E5B9) ^ blk) & ((1 << 64) - 1)
            keys.append((idx, running_hash))

        # Find contiguous prefix hit across HBM and Host DRAM.
        for idx, key in enumerate(keys):
            if key in self._hbm:
                self._hbm.move_to_end(key)
                hbm_matched = idx + 1
            elif key in self._host:
                host_matched = idx + 1
            else:
                break

        total_matched_blocks = max(hbm_matched, host_matched)
        host_promoted_blocks = max(0, total_matched_blocks - hbm_matched)
        fill_pages = math.ceil(host_promoted_blocks / self.page_blocks) if host_promoted_blocks > 0 else 0
        self.hbm_hits_tokens += hbm_matched * BLOCK_TOKENS
        self.host_hits_tokens += host_promoted_blocks * BLOCK_TOKENS

        spilled_blocks = 0
        for key in keys:
            if key in self._hbm:
                self._hbm.move_to_end(key)
            else:
                if key in self._host:
                    del self._host[key]
                self._hbm[key] = None
                if len(self._hbm) > self.hbm_cap_blocks:
                    evicted, _ = self._hbm.popitem(last=False)
                    if self.host_cap_blocks > 0:
                        self._host[evicted] = None
                        spilled_blocks += 1
                        if len(self._host) > self.host_cap_blocks:
                            self._host.popitem(last=False)

        spill_pages = math.ceil(spilled_blocks / self.page_blocks) if spilled_blocks > 0 else 0
        self.host_fills_pages += fill_pages
        self.host_spills_pages += spill_pages
        return total_matched_blocks * BLOCK_TOKENS, fill_pages, spill_pages


@dataclass
class _ReqState:
    ev: TraceEvent
    arrived_s: float
    cached_tokens: int = 0
    prefill_rem: int = 0
    prefill_pos: int = 0
    host_fill_pages: int = 0
    host_spill_pages: int = 0
    swa_replay_needed: bool = False
    prefill_done_s: float | None = None
    ready_for_decode_s: float | None = None
    first_tok_s: float | None = None
    done_s: float | None = None
    generated: int = 0
    al_accum: float = 0.0
    dp_group: int = 0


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
class DSV41ReplayResult:
    """End-to-end replay summary for DeepSeek-V4.1-Flash."""

    deployment: DeploymentMode
    regime: str
    chips: int
    expert_dtype: str
    kv_dtype: str
    dspark_enabled: bool
    concurrency_lanes: int
    wall_s: float
    completed_requests: int
    prompt_tokens: int
    cached_tokens: int
    prefill_tokens: int
    output_tokens: int
    tok_per_s_per_chip: float
    m_tok_per_usd: float
    output_tok_per_s_per_chip: float
    cache_read_pct: float
    ttft_ms_p50: float
    ttft_ms_p90: float
    tpot_ms_p50: float
    tpot_ms_p90: float
    interactivity_p50: float
    interactivity_p90: float
    e2e_intvty_p90: float
    prefill_steps: int
    decode_steps: int
    mean_prefill_step_ms: float
    mean_decode_step_ms: float
    prefill_busy_pct: float
    decode_busy_pct: float
    pd_handoff_ms_p50: float
    fits_in_hbm: bool
    free_hbm_for_kv_gib: float
    breakdown_s: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "deployment": self.deployment,
            "regime": self.regime,
            "chips": self.chips,
            "expert_dtype": self.expert_dtype,
            "kv_dtype": self.kv_dtype,
            "dspark_enabled": self.dspark_enabled,
            "concurrency_lanes": self.concurrency_lanes,
            "wall_s": round(self.wall_s, 3),
            "completed_requests": self.completed_requests,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "prefill_tokens": self.prefill_tokens,
            "output_tokens": self.output_tokens,
            "tok_per_s_per_chip": round(self.tok_per_s_per_chip, 2),
            "m_tok_per_usd": round(self.m_tok_per_usd, 2),
            "output_tok_per_s_per_chip": round(self.output_tok_per_s_per_chip, 2),
            "cache_read_pct": round(self.cache_read_pct, 2),
            "ttft_ms_p50": round(self.ttft_ms_p50, 1),
            "ttft_ms_p90": round(self.ttft_ms_p90, 1),
            "tpot_ms_p50": round(self.tpot_ms_p50, 2),
            "tpot_ms_p90": round(self.tpot_ms_p90, 2),
            "interactivity_p50": round(self.interactivity_p50, 2),
            "interactivity_p90": round(self.interactivity_p90, 2),
            "e2e_intvty_p90": round(self.e2e_intvty_p90, 2),
            "prefill_steps": self.prefill_steps,
            "decode_steps": self.decode_steps,
            "mean_prefill_step_ms": round(self.mean_prefill_step_ms, 2),
            "mean_decode_step_ms": round(self.mean_decode_step_ms, 2),
            "prefill_busy_pct": round(self.prefill_busy_pct, 1),
            "decode_busy_pct": round(self.decode_busy_pct, 1),
            "pd_handoff_ms_p50": round(self.pd_handoff_ms_p50, 2),
            "fits_in_hbm": self.fits_in_hbm,
            "free_hbm_for_kv_gib": round(self.free_hbm_for_kv_gib, 2),
            "breakdown_s": {k: round(v, 3) for k, v in sorted(self.breakdown_s.items())},
        }


def _aggregate_result(
    *,
    deployment: DeploymentMode,
    cfg: DeepSeekV41CostConfig,
    total_chips: int,
    lanes: int,
    reqs: list[_ReqState],
    wall_s: float,
    prefill_steps: int,
    decode_steps: int,
    prefill_busy_s: float,
    decode_busy_s: float,
    handoffs_ms: list[float],
    breakdown_s: dict[str, float],
    fits_in_hbm: bool,
    free_hbm_gib: float,
    hw: Trn2Spec,
) -> DSV41ReplayResult:
    prompt_toks = sum(r.ev.prompt_tokens for r in reqs)
    cached_toks = sum(r.cached_tokens for r in reqs)
    prefill_toks = sum(max(1, r.ev.prompt_tokens - r.cached_tokens) for r in reqs)
    out_toks = sum(r.generated for r in reqs)
    ttfts_ms = [(r.first_tok_s - r.arrived_s) * 1e3 for r in reqs if r.first_tok_s is not None]
    tpots_ms: list[float] = []
    e2e_intvtys: list[float] = []
    for r in reqs:
        if r.first_tok_s is not None and r.done_s is not None:
            if r.generated > 1:
                gen_ms = max(0.1, (r.done_s - r.first_tok_s) * 1e3)
                tpots_ms.append(gen_ms / (r.generated - 1))
            total_s = max(1e-4, r.done_s - r.arrived_s)
            e2e_intvtys.append(r.generated / total_s)

    tput_chip = (prompt_toks + out_toks) / wall_s / total_chips if wall_s > 0 else 0.0
    out_tput_chip = out_toks / wall_s / total_chips if wall_s > 0 else 0.0
    m_tok_usd = tput_chip * (3600.0 / hw.usd_per_chip_hr) / 1e6
    tpot_p50 = statistics.median(tpots_ms) if tpots_ms else 0.0
    tpot_p90 = _percentile(tpots_ms, 90.0) if tpots_ms else 0.0
    intv_p50 = (1000.0 / tpot_p50) if tpot_p50 > 0 else 0.0
    intv_p90 = (1000.0 / tpot_p90) if tpot_p90 > 0 else 0.0
    # Lower 10th percentile of E2E interactivity = P90 slowest E2E speed
    e2e_p90 = _percentile(e2e_intvtys, 10.0) if e2e_intvtys else 0.0

    return DSV41ReplayResult(
        deployment=deployment,
        regime=cfg.regime,
        chips=total_chips,
        expert_dtype=cfg.expert_dtype,
        kv_dtype=cfg.kv_dtype,
        dspark_enabled=cfg.dspark_enabled,
        concurrency_lanes=lanes,
        wall_s=wall_s,
        completed_requests=len(reqs),
        prompt_tokens=prompt_toks,
        cached_tokens=cached_toks,
        prefill_tokens=prefill_toks,
        output_tokens=out_toks,
        tok_per_s_per_chip=tput_chip,
        m_tok_per_usd=m_tok_usd,
        output_tok_per_s_per_chip=out_tput_chip,
        cache_read_pct=(100.0 * cached_toks / prompt_toks) if prompt_toks > 0 else 0.0,
        ttft_ms_p50=statistics.median(ttfts_ms) if ttfts_ms else 0.0,
        ttft_ms_p90=_percentile(ttfts_ms, 90.0),
        tpot_ms_p50=tpot_p50,
        tpot_ms_p90=tpot_p90,
        interactivity_p50=intv_p50,
        interactivity_p90=intv_p90,
        e2e_intvty_p90=e2e_p90,
        prefill_steps=prefill_steps,
        decode_steps=decode_steps,
        mean_prefill_step_ms=(1e3 * prefill_busy_s / prefill_steps) if prefill_steps > 0 else 0.0,
        mean_decode_step_ms=(1e3 * decode_busy_s / decode_steps) if decode_steps > 0 else 0.0,
        prefill_busy_pct=(100.0 * prefill_busy_s / wall_s) if wall_s > 0 else 0.0,
        decode_busy_pct=(100.0 * decode_busy_s / wall_s) if wall_s > 0 else 0.0,
        pd_handoff_ms_p50=statistics.median(handoffs_ms) if handoffs_ms else 0.0,
        fits_in_hbm=fits_in_hbm,
        free_hbm_for_kv_gib=free_hbm_gib,
        breakdown_s=breakdown_s,
    )


def run_replay(
    events: list[TraceEvent],
    *,
    deployment: DeploymentMode = "8p8d",
    cost_config: DeepSeekV41CostConfig | None = None,
    cost_model: DeepSeekV41CostModel | None = None,
    prefill_chunk: int = 2048,
    decode_seats: int | None = None,
    host_kv_tier_gib: float = 512.0,
) -> DSV41ReplayResult:
    """Run a deterministic virtual-clock replay for `8p8d`, `1x8_colo`, or `1x16_colo`."""
    hw = Trn2Spec()
    model_cfg = DeepSeekV41Config()

    if deployment == "8p8d":
        pool_chips = 8
        total_chips = 16
    elif deployment == "1x8_colo":
        pool_chips = 8
        total_chips = 8
    elif deployment == "1x16_colo":
        pool_chips = 16
        total_chips = 16
    else:
        raise ValueError(f"Unknown deployment mode: {deployment!r}")

    if cost_model is not None:
        cm = cost_model
        cfg = cm.cfg
    else:
        base_cfg = cost_config or DeepSeekV41CostConfig.target(chips=pool_chips)
        if base_cfg.chips != pool_chips:
            from dataclasses import replace
            base_cfg = replace(base_cfg, chips=pool_chips)
        cfg = base_cfg
        cm = DeepSeekV41CostModel(cfg, model=model_cfg, hw=hw)

    budget = compute_memory_budget(
        model_cfg,
        hw,
        chips=pool_chips,
        tp=cfg.tp,
        expert_dtype=cfg.expert_dtype if cfg.expert_dtype != "mxfp4_ideal" else "mxfp4",
        dense_dtype=cfg.dense_dtype,
        kv_dtype=cfg.kv_dtype,
        include_dspark=cfg.dspark_enabled,
        host_kv_tier_gib=host_kv_tier_gib,
    )
    cache = PrefixCache(
        hbm_capacity_tokens=max(model_cfg.max_position_embeddings, budget.max_global_kv_tokens_in_hbm),
        host_capacity_tokens=budget.host_kv_capacity_tokens,
        page_tokens=cfg.host_kv_page_tokens,
    )

    dp = cfg.dp
    max_decode_seats = decode_seats if decode_seats is not None else (dp * 6)
    lanes = sum(1 for e in events if e.after_rid is None)

    # Dependency graph for closed-loop multi-turn arrivals
    children: dict[int, list[TraceEvent]] = {}
    pending_arrivals: list[tuple[float, TraceEvent]] = []
    for e in events:
        if e.after_rid is None:
            pending_arrivals.append((e.arrive_s, e))
        else:
            children.setdefault(e.after_rid, []).append(e)
    pending_arrivals.sort(key=lambda x: (x[0], x[1].rid))

    def _admit_event(ev: TraceEvent, now_s: float, group_idx: int) -> _ReqState:
        cached, fills, spills = cache.lookup_and_insert(ev.prompt_blocks)
        # Never skip the final token (always prefill at least 1 token to sample token 1).
        cached = min(cached, max(0, ev.prompt_tokens - 1))
        rem = ev.prompt_tokens - cached
        return _ReqState(
            ev=ev,
            arrived_s=now_s,
            cached_tokens=cached,
            prefill_rem=rem,
            prefill_pos=cached,
            host_fill_pages=fills,
            host_spill_pages=spills,
            swa_replay_needed=cfg.ced_enabled,
            dp_group=group_idx,
        )

    completed: list[_ReqState] = []
    breakdown_s: dict[str, float] = {}
    prefill_steps = 0
    decode_steps = 0
    prefill_busy_s = 0.0
    decode_busy_s = 0.0
    handoffs_ms: list[float] = []
    rr_group = 0

    def _add_breakdown(bd: dict[str, float]) -> None:
        for k, v in bd.items():
            breakdown_s[k] = breakdown_s.get(k, 0.0) + v / 1e3

    def _unlock_children(req: _ReqState) -> None:
        assert req.done_s is not None
        for ch in children.pop(req.ev.rid, []):
            pending_arrivals.append((req.done_s + ch.think_s, ch))
        pending_arrivals.sort(key=lambda x: (x[0], x[1].rid))

    def _step_decode_tokens(active: list[_ReqState], now_s: float) -> list[_ReqState]:
        al = cfg.dspark_al if cfg.dspark_enabled else 1.0
        still_active: list[_ReqState] = []
        for r in active:
            if r.first_tok_s is None:
                r.first_tok_s = now_s
            r.al_accum += al
            commit = int(r.al_accum)
            r.al_accum -= commit
            commit = max(1, commit)
            r.generated = min(r.ev.max_tokens, r.generated + commit)
            if r.generated >= r.ev.max_tokens:
                r.done_s = now_s
                completed.append(r)
                _unlock_children(r)
            else:
                still_active.append(r)
        return still_active

    if deployment != "8p8d":
        # ── Colocated single-replica event loop ────────────────────────────────
        clock = VirtualClock()
        prefill_q: list[_ReqState] = []
        decode_active: list[_ReqState] = []
        decode_wait: list[_ReqState] = []
        prefer_decode = False

        while pending_arrivals or prefill_q or decode_active or decode_wait:
            # Admit all events that have arrived by clock.now_s
            while pending_arrivals and pending_arrivals[0][0] <= clock.now_s + 1e-9:
                t_arr, ev = pending_arrivals.pop(0)
                prefill_q.append(_admit_event(ev, t_arr, rr_group % dp))
                rr_group += 1

            # Promote waiting post-prefill requests into decode seats
            while decode_wait and len(decode_active) < max_decode_seats:
                decode_active.append(decode_wait.pop(0))

            if not prefill_q and not decode_active:
                clock.advance_to(pending_arrivals[0][0])
                continue

            # Alternate prefill chunks and decode steps when both have work
            do_prefill = bool(prefill_q) and (not decode_active or not prefer_decode)
            if do_prefill:
                # Pick up to `dp` requests (one per DP group) for one lockstep prefill chunk
                picked = prefill_q[:dp]
                toks = 0
                max_ctx = 0
                fills = 0
                spills = 0
                for r in picked:
                    take = min(prefill_chunk, r.prefill_rem)
                    toks += take
                    r.prefill_pos += take
                    r.prefill_rem -= take
                    max_ctx = max(max_ctx, r.prefill_pos)
                    fills += r.host_fill_pages
                    spills += r.host_spill_pages
                    r.host_fill_pages = 0
                    r.host_spill_pages = 0

                chunk_used = 512 if max(min(prefill_chunk, r.prefill_pos) for r in picked) <= 512 and toks <= 512 * len(picked) else prefill_chunk
                summary = StepSummary(
                    step_kind="prefill",
                    groups_total=dp,
                    groups_busy=len(picked),
                    is_sp=(len(picked) == dp),
                    prefill_tokens=toks,
                    prefill_chunk=chunk_used,
                    max_context=max_ctx,
                    host_kv_fills=fills,
                    host_kv_spills=spills,
                )
                cost = cm.price_step(summary)
                # Pay CED SWA-128 bounded replay once for requests finishing prefill
                finishing = [r for r in picked if r.prefill_rem <= 0]
                replay_ms = cm.price_swa_replay_ms(model_cfg.sliding_window, len(finishing)) if finishing else 0.0
                total_step_ms = cost.total_ms + replay_ms
                clock.advance_ms(total_step_ms)
                prefill_steps += 1
                prefill_busy_s += (cost.device_ms + replay_ms) / 1e3
                _add_breakdown(cost.breakdown)
                if replay_ms > 0:
                    breakdown_s["ced_swa_replay_ms"] = breakdown_s.get("ced_swa_replay_ms", 0.0) + replay_ms / 1e3

                remaining_q: list[_ReqState] = []
                for r in prefill_q:
                    if r.prefill_rem <= 0:
                        r.prefill_done_s = clock.now_s
                        r.ready_for_decode_s = clock.now_s
                        decode_wait.append(r)
                    else:
                        remaining_q.append(r)
                prefill_q = remaining_q
                prefer_decode = True
            else:
                block_w = model_cfg.dspark_block_size if cfg.dspark_enabled else 1
                max_ctx = max(r.ev.prompt_tokens + r.generated for r in decode_active)
                summary = StepSummary(
                    step_kind="verify" if cfg.dspark_enabled else "decode",
                    groups_total=dp,
                    groups_busy=min(dp, len(decode_active)),
                    decode_seqs=len(decode_active),
                    decode_rows=len(decode_active) * block_w,
                    verify_blocks=len(decode_active) if cfg.dspark_enabled else 0,
                    draft_tokens=(block_w - 1) if cfg.dspark_enabled else 0,
                    max_context=max_ctx,
                )
                cost = cm.price_step(summary)
                clock.advance_ms(cost.total_ms)
                decode_steps += 1
                decode_busy_s += cost.device_ms / 1e3
                _add_breakdown(cost.breakdown)
                decode_active = _step_decode_tokens(decode_active, clock.now_s)
                prefer_decode = False

        wall_s = clock.now_s
    else:
        # ── Disaggregated 8P:8D dual-pool asynchronous event loop ──────────────
        p_clock = VirtualClock()
        d_clock = VirtualClock()
        p_queue: list[_ReqState] = []
        d_ready: list[_ReqState] = []  # requests exported from P, waiting for D seat
        d_active: list[_ReqState] = []

        while pending_arrivals or p_queue or d_ready or d_active:
            # Always keep d_ready ordered by hand-off arrival time
            d_ready.sort(key=lambda r: (r.ready_for_decode_s or 0.0, r.ev.rid))

            # Admit any arrivals/handoffs already ready at each pool's current clock
            while pending_arrivals and pending_arrivals[0][0] <= p_clock.now_s + 1e-9:
                t_arr, ev = pending_arrivals.pop(0)
                p_queue.append(_admit_event(ev, t_arr, rr_group % dp))
                rr_group += 1

            while (
                d_ready
                and (d_ready[0].ready_for_decode_s or 0.0) <= d_clock.now_s + 1e-9
                and len(d_active) < max_decode_seats
            ):
                d_active.append(d_ready.pop(0))

            # Compute each pool's earliest next actionable timestamp (exact discrete-event causality)
            next_p = p_clock.now_s if p_queue else (
                max(p_clock.now_s, pending_arrivals[0][0]) if pending_arrivals else float("inf")
            )
            if d_active:
                next_d = d_clock.now_s
            elif d_ready and len(d_active) < max_decode_seats:
                next_d = max(d_clock.now_s, d_ready[0].ready_for_decode_s or 0.0)
            else:
                next_d = float("inf")

            if math.isinf(next_p) and math.isinf(next_d):
                break

            if next_p <= next_d:
                p_clock.advance_to(next_p)
                while pending_arrivals and pending_arrivals[0][0] <= p_clock.now_s + 1e-9:
                    t_arr, ev = pending_arrivals.pop(0)
                    p_queue.append(_admit_event(ev, t_arr, rr_group % dp))
                    rr_group += 1
                if not p_queue:
                    continue
                picked = p_queue[:dp]
                toks = 0
                max_ctx = 0
                fills = 0
                spills = 0
                for r in picked:
                    take = min(prefill_chunk, r.prefill_rem)
                    toks += take
                    r.prefill_pos += take
                    r.prefill_rem -= take
                    max_ctx = max(max_ctx, r.prefill_pos)
                    fills += r.host_fill_pages
                    spills += r.host_spill_pages
                    r.host_fill_pages = 0
                    r.host_spill_pages = 0

                chunk_used = 512 if toks <= 512 * len(picked) else prefill_chunk
                summary = StepSummary(
                    step_kind="prefill",
                    groups_total=dp,
                    groups_busy=len(picked),
                    is_sp=(len(picked) == dp),
                    prefill_tokens=toks,
                    prefill_chunk=chunk_used,
                    max_context=max_ctx,
                    host_kv_fills=fills,
                    host_kv_spills=spills,
                )
                cost = cm.price_step(summary)
                finishing = [r for r in picked if r.prefill_rem <= 0]
                replay_ms = cm.price_swa_replay_ms(model_cfg.sliding_window, len(finishing)) if finishing else 0.0
                p_clock.advance_ms(cost.total_ms + replay_ms)
                prefill_steps += 1
                prefill_busy_s += (cost.device_ms + replay_ms) / 1e3
                _add_breakdown(cost.breakdown)
                if replay_ms > 0:
                    breakdown_s["ced_swa_replay_ms"] = breakdown_s.get("ced_swa_replay_ms", 0.0) + replay_ms / 1e3

                remaining_p: list[_ReqState] = []
                for r in p_queue:
                    if r.prefill_rem <= 0:
                        r.prefill_done_s = p_clock.now_s
                        hoff_ms = cm.price_pd_handoff_ms(r.ev.prompt_tokens)
                        handoffs_ms.append(hoff_ms)
                        r.ready_for_decode_s = p_clock.now_s + hoff_ms / 1e3
                        d_ready.append(r)
                    else:
                        remaining_p.append(r)
                p_queue = remaining_p
            else:
                d_clock.advance_to(next_d)
                while (
                    d_ready
                    and (d_ready[0].ready_for_decode_s or 0.0) <= d_clock.now_s + 1e-9
                    and len(d_active) < max_decode_seats
                ):
                    d_active.append(d_ready.pop(0))
                if not d_active:
                    continue
                block_w = model_cfg.dspark_block_size if cfg.dspark_enabled else 1
                max_ctx = max(r.ev.prompt_tokens + r.generated for r in d_active)
                summary = StepSummary(
                    step_kind="verify" if cfg.dspark_enabled else "decode",
                    groups_total=dp,
                    groups_busy=min(dp, len(d_active)),
                    decode_seqs=len(d_active),
                    decode_rows=len(d_active) * block_w,
                    verify_blocks=len(d_active) if cfg.dspark_enabled else 0,
                    draft_tokens=(block_w - 1) if cfg.dspark_enabled else 0,
                    max_context=max_ctx,
                )
                cost = cm.price_step(summary)
                d_clock.advance_ms(cost.total_ms)
                decode_steps += 1
                decode_busy_s += cost.device_ms / 1e3
                _add_breakdown(cost.breakdown)
                d_active = _step_decode_tokens(d_active, d_clock.now_s)

        wall_s = max(p_clock.now_s, d_clock.now_s)

    return _aggregate_result(
        deployment=deployment,
        cfg=cfg,
        total_chips=total_chips,
        lanes=lanes,
        reqs=completed,
        wall_s=wall_s,
        prefill_steps=prefill_steps,
        decode_steps=decode_steps,
        prefill_busy_s=prefill_busy_s,
        decode_busy_s=decode_busy_s,
        handoffs_ms=handoffs_ms,
        breakdown_s=breakdown_s,
        fits_in_hbm=budget.fits_in_hbm,
        free_hbm_gib=budget.free_hbm_for_kv_gib,
        hw=hw,
    )
