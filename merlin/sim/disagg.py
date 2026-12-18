"""Model-agnostic disaggregated P/D, varlen packing, and coalesced-DP simulation runner (`merlin.sim.disagg`).

Implements the duck-typed `AgentXHarness` runner protocol (`replicas`, `submit`, `step_replica`)
with zero model-stack imports so Qwen, GLM, and Ergo can all simulate:

  1. Disaggregated Prefill + Decode pools (`PrefillReplica` + `DecodeReplica`) with heterogeneous
     `(chips, tp, dp, ep, mtp_k, buckets)` and an explicit `LinkSpec` for layer-pipelined P->D
     KV+state delta transfer and sparse indexer-resident prefix caching.
  2. Varlen / ragged continuous prefill packing (`pack_mode="varlen"`), packing chunks from
     multiple arriving requests up to a fixed `T_chip * dp` budget with exact fill-efficiency
     tracking (no greedy 1-chunk-per-DP-group SPMD idling).
  3. Colocated unified replicas (`prefill_pool=None`) with optional `pack_mode="coalesced_dp"`
     (briefly holds incoming chunks to coalesce across DP groups) or `"varlen"`, enabling direct
     apples-to-apples comparisons against disaggregated P/D on the same trace and cost models.
  4. Stochastic or deterministic MTP acceptance matching `AL(k)` (`1..k+1` tokens per decode step).
"""

from __future__ import annotations

import math
import random
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from .hardware import Hardware
from .memory import ClusterMemoryAudit, CoreHbmBudget, HostRamPoolAllocation, audit_cluster_memory
from .runner import VirtualClock
from .schema import StepCost, StepCostModel, StepSummary

BLOCK_TOKENS = 32


@dataclass(frozen=True)
class PoolSpec:
    """Configuration of one homogeneous serving pool (prefill, decode, or unified)."""

    role: str  # "prefill" | "decode" | "unified"
    chips_per_replica: int
    replicas: int = 1
    dp: int = 1
    max_num_seqs_per_group: int = 16
    kv_tokens_per_group: int = 2_000_000
    pack_mode: str = "varlen"  # "chunked" | "varlen" | "coalesced_dp"
    max_prefill_tokens_per_group: int = 2048
    coalesce_wait_ms: float = 15.0  # only used by pack_mode="coalesced_dp"
    mtp_k: int = 0
    al: float = 1.0  # expected accepted tokens per decode step (1.0 when mtp_k=0)
    stochastic_mtp: bool = True
    block_size: int = BLOCK_TOKENS
    # Host-tier capacity & effective cache derating (snapshot overhead, raw units, fragmentation)
    host_kv_gib_per_rank: float = 0.0
    host_kv_tokens_per_group: int = 0
    staging_gib_per_rank: float = 0.0
    effective_cache_factor: float = 1.0
    hbm_budget: CoreHbmBudget | None = None

    @property
    def total_chips(self) -> int:
        return self.chips_per_replica * self.replicas

    @property
    def effective_cache_tokens_per_group(self) -> int:
        raw = self.kv_tokens_per_group + self.host_kv_tokens_per_group
        eff = int(max(self.block_size, raw * self.effective_cache_factor))
        return max(self.block_size, (eff // self.block_size) * self.block_size)


class ScaledCostModel:
    """Thin `StepCostModel` wrapper that scales step times by `scale` (for joint cache-cliff stress tests)."""

    def __init__(self, base: StepCostModel, scale: float = 1.0) -> None:
        if scale <= 0.0:
            raise ValueError(f"step scale must be > 0, got {scale}")
        self.base = base
        self.scale = scale
        self.name = f"{getattr(base, 'name', 'cost')}*x{scale:.2f}"

    def price_step(self, step: StepSummary) -> StepCost:
        c = self.base.price_step(step)
        if self.scale == 1.0:
            return c
        return StepCost(
            device_ms=c.device_ms * self.scale,
            host_ms=c.host_ms * self.scale,
            breakdown={k: v * self.scale for k, v in c.breakdown.items()},
        )


@dataclass(frozen=True)
class LinkSpec:
    """P->D KV+state handoff and sparse prefix-cache residency model."""

    mode: str = "neuronlink"  # "neuronlink" | "host_dram"
    pipelined: bool = True
    kv_bytes_per_token: float = 26_880.0
    state_bytes_per_req: float = 117e6  # recurrent state (e.g., GDN/KDA); 0 for pure attention
    # If True, Prefill pool keeps compressed indexer keys resident in HBM and fetches only selected
    # top-K KV blocks on demand from Decode HBM (`sparse_fetch_bytes_per_turn`) on prefix hits.
    prefill_indexer_resident: bool = True
    sparse_fetch_bytes_per_turn: float = 100e6  # ~2k-4k union KV blocks * 26.9 KB


@dataclass
class _DisaggReq:
    rid: int
    block_keys: list[int]
    prompt: int
    max_new: int
    arrive_s: float
    affinity: Any
    # Target decode placement (chosen at arrival for prefix-cache affinity)
    decode_replica_id: int = 0
    decode_group: int = 0
    cached_tokens: int = 0
    why: str = "free"
    # Prefill progress
    pre_done: int = 0
    pre_start_s: float | None = None
    pre_wall_ms: float = 0.0
    # Handoff & decode progress
    t_ready_s: float = 0.0
    first_token_s: float | None = None
    last_token_s: float | None = None
    n_out: int = 0
    frac_out: float = 0.0
    admitted_kv_tokens: int = 0
    # Accounting
    p2d_bytes: int = 0
    p2d_exposed_ms: float = 0.0
    sparse_fetch_bytes: int = 0


def _chain_block_keys(ids: list[int], salt: Any, block_size: int = BLOCK_TOKENS) -> list[int]:
    keys: list[int] = []
    h = hash(("salt", salt))
    n_blocks = len(ids) // block_size
    for j in range(n_blocks):
        start = j * block_size
        h = hash((h, tuple(ids[start : start + block_size])))
        keys.append(h)
    return keys


class _GroupPrefixCache:
    """Lightweight exact-capacity LRU prefix-block cache for one DP group."""

    def __init__(self, cap_tokens: int, block_size: int = BLOCK_TOKENS) -> None:
        self.cap_blocks = max(1, cap_tokens // block_size)
        self.block_size = block_size
        # block_key -> refcount (live active requests pinning this block)
        self._pinned: dict[int, int] = {}
        # LRU of cached prefix block keys (both pinned and unpinned)
        self._lru: OrderedDict[int, int] = OrderedDict()
        self.evictions = 0
        self.hits = 0
        self.queries = 0

    @property
    def used_blocks(self) -> int:
        return len(self._lru)

    @property
    def free_blocks(self) -> int:
        return max(0, self.cap_blocks - len(self._lru))

    def match_depth(self, keys: list[int], prompt_tokens: int) -> int:
        """Deepest contiguous cached prefix strictly shorter than `prompt_tokens`."""
        self.queries += 1
        max_blocks = max(0, (prompt_tokens - 1) // self.block_size)
        depth_blocks = 0
        for k in keys[:max_blocks]:
            if k in self._lru:
                depth_blocks += 1
            else:
                break
        if depth_blocks > 0:
            self.hits += 1
        return depth_blocks * self.block_size

    def can_fit(self, new_blocks: int) -> bool:
        if new_blocks <= self.free_blocks:
            return True
        reclaimable = sum(1 for k in self._lru if self._pinned.get(k, 0) == 0)
        return (self.free_blocks + reclaimable) >= new_blocks

    def pin_and_insert(self, keys: list[int], extra_gen_blocks: int = 0) -> bool:
        """Pin existing blocks and allocate missing ones, evicting unpinned LRU entries if needed."""
        missing = [k for k in keys if k not in self._lru]
        need = len(missing) + max(0, extra_gen_blocks)
        if not self.can_fit(need):
            return False
        # Evict unpinned LRU blocks until room exists.
        while len(self._lru) + need > self.cap_blocks:
            victim = None
            for k in self._lru:
                if self._pinned.get(k, 0) == 0:
                    victim = k
                    break
            if victim is None:
                return False
            del self._lru[victim]
            self.evictions += 1
        for k in keys:
            self._lru[k] = 1
            self._lru.move_to_end(k)
            self._pinned[k] = self._pinned.get(k, 0) + 1
        return True

    def unpin(self, keys: list[int]) -> None:
        for k in keys:
            rc = self._pinned.get(k, 0)
            if rc <= 1:
                self._pinned.pop(k, None)
            else:
                self._pinned[k] = rc - 1


def _sample_mtp_tokens(al: float, mtp_k: int, rng: random.Random) -> int:
    """Sample accepted tokens in `[1, mtp_k + 1]` with exact mean `al` (truncated geometric-like)."""
    if mtp_k <= 0 or al <= 1.0:
        return 1
    max_tok = mtp_k + 1
    if al >= max_tok:
        return max_tok
    # Two-point or geometric distribution with exact expectation `al`.
    # Solve p in (0, 1) for truncated geometric: E[min(1 + Geom(1-p), max_tok)] = (1 - p^max_tok)/(1 - p) = al.
    lo, hi = 0.0, 0.9999
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        val = (1.0 - mid ** max_tok) / (1.0 - mid)
        if val < al:
            lo = mid
        else:
            hi = mid
    p = 0.5 * (lo + hi)
    acc = 1
    while acc < max_tok and rng.random() < p:
        acc += 1
    return acc


class _ReplicaSchedHandle:
    """Minimal `.idle()` interface expected by `AgentXHarness`."""

    def __init__(self, owner: Any) -> None:
        self._owner = owner

    def idle(self) -> bool:
        return self._owner.is_idle()


class PrefillReplica:
    """Dedicated prefill replica supporting varlen/ragged packing or 1-chunk-per-DP-group execution."""

    def __init__(
        self,
        replica_id: int,
        spec: PoolSpec,
        cost_model: StepCostModel,
        hw: Hardware,
        link: LinkSpec,
    ) -> None:
        self.replica_id = replica_id
        self.role = "prefill"
        self.spec = spec
        self.cost = cost_model
        self.hw = hw
        self.link = link
        self.clock = VirtualClock()
        self.sched = _ReplicaSchedHandle(self)
        self.queue: list[_DisaggReq] = []
        # Telemetry
        self.steps = 0
        self.packed_tokens_total = 0
        self.budget_tokens_total = 0
        self.varlen_seqs_total = 0

    @property
    def load(self) -> int:
        return len(self.queue)

    def is_idle(self) -> bool:
        return not self.queue

    def enqueue(self, req: _DisaggReq) -> None:
        if self.is_idle():
            self.clock.advance_to(req.arrive_s)
        self.queue.append(req)

    def step(self) -> tuple[float, list[_DisaggReq], dict[str, float]]:
        if not self.queue:
            return 0.0, [], {}
        now = self.clock.now_s
        spec = self.spec
        dp = spec.dp
        t_grp = spec.max_prefill_tokens_per_group
        total_budget = t_grp * dp

        selected: list[tuple[_DisaggReq, int]] = []
        if spec.pack_mode == "varlen":
            # Pack chunks from queued requests into one flat `total_budget`-token varlen forward.
            rem_budget = total_budget
            for req in self.queue:
                if rem_budget <= 0:
                    break
                need = max(1, (req.prompt - req.cached_tokens) - req.pre_done)
                take = min(need, rem_budget)
                selected.append((req, take))
                rem_budget -= take
            packed_tok = total_budget - rem_budget
            groups_busy = dp if packed_tok >= t_grp else max(1, int(math.ceil(packed_tok / max(1, t_grp))))
            # Varlen across all DP chips always distributes tokens evenly across all `dp` groups.
            if len(selected) >= dp or packed_tok >= t_grp:
                groups_busy = dp
            chunk_for_price = min(t_grp, max(1, int(math.ceil(packed_tok / max(1, groups_busy)))))
            pack_eff = packed_tok / max(1.0, float(total_budget))
        else:
            # Chunked (at most 1 request per DP group)
            for req in self.queue[:dp]:
                need = max(1, (req.prompt - req.cached_tokens) - req.pre_done)
                take = min(need, t_grp)
                selected.append((req, take))
            packed_tok = sum(t for _, t in selected)
            groups_busy = max(1, len(selected))
            chunk_for_price = max(t for _, t in selected)
            pack_eff = packed_tok / max(1.0, float(t_grp * groups_busy))

        max_ctx = max(r.cached_tokens + r.pre_done + take for r, take in selected)
        mean_ctx = int(sum(r.cached_tokens + r.pre_done + take for r, take in selected) / len(selected))

        # Sparse KV fetch bytes for requests touching a cached prefix on this step
        sparse_fetch = 0
        for r, _ in selected:
            if r.pre_done == 0 and r.cached_tokens > 0:
                if self.link.prefill_indexer_resident:
                    fb = int(self.link.sparse_fetch_bytes_per_turn)
                else:
                    fb = int(r.cached_tokens * self.link.kv_bytes_per_token)
                r.sparse_fetch_bytes += fb
                sparse_fetch += fb

        summary = StepSummary(
            step_kind="prefill",
            groups_total=dp,
            groups_busy=groups_busy,
            prefill_tokens=packed_tok,
            prefill_chunk=chunk_for_price,
            max_context=max_ctx,
            mean_context=mean_ctx,
            varlen_seqs=len(selected),
            pack_efficiency=pack_eff,
            pool_role="prefill",
            sparse_kv_fetch_bytes=sparse_fetch,
        )
        cost = self.cost.price_step(summary)
        dt_ms = cost.total_ms
        # Add exposed sparse KV fetch latency if not already priced inside cost.kv_transfer_ms
        extra_fetch_ms = 0.0
        if sparse_fetch > 0 and cost.kv_transfer_ms == 0.0:
            extra_fetch_ms = self.hw.p2d_transfer_ms(
                sparse_fetch,
                chips_sender=spec.chips_per_replica,
                link=self.link.mode,
                pipelined=self.link.pipelined,
                prefill_ms=cost.device_ms,
            )
            dt_ms += extra_fetch_ms

        self.clock.advance_ms(dt_ms)
        self.steps += 1
        self.packed_tokens_total += packed_tok
        self.budget_tokens_total += total_budget
        self.varlen_seqs_total += len(selected)

        completed: list[_DisaggReq] = []
        for r, take in selected:
            if r.pre_start_s is None:
                r.pre_start_s = now
            r.pre_done += take
            r.pre_wall_ms += dt_ms
            if r.pre_done >= max(1, r.prompt - r.cached_tokens):
                r.first_token_s = self.clock.now_s
                completed.append(r)
        if completed:
            done_set = {r.rid for r in completed}
            self.queue = [r for r in self.queue if r.rid not in done_set]

        br = dict(cost.breakdown)
        if extra_fetch_ms > 0.0:
            br["prefill.sparse_kv_fetch"] = br.get("prefill.sparse_kv_fetch", 0.0) + extra_fetch_ms
        return dt_ms, completed, br


class DecodeReplica:
    """Dedicated decode+MTP replica with per-DP-group prefix cache and zero prefill HOL stalls."""

    def __init__(
        self,
        replica_id: int,
        spec: PoolSpec,
        cost_model: StepCostModel,
        seed: int = 42,
    ) -> None:
        self.replica_id = replica_id
        self.role = "decode"
        self.spec = spec
        self.cost = cost_model
        self.clock = VirtualClock()
        self.sched = _ReplicaSchedHandle(self)
        self.rng = random.Random(seed + replica_id * 997)
        self.caches = [
            _GroupPrefixCache(spec.effective_cache_tokens_per_group, spec.block_size) for _ in range(spec.dp)
        ]
        self.running: list[list[_DisaggReq]] = [[] for _ in range(spec.dp)]
        self.waiting: list[list[_DisaggReq]] = [[] for _ in range(spec.dp)]
        self.inbound: list[_DisaggReq] = []  # in-flight P->D handoffs sorted/checked by t_ready_s
        self.assigned_inflight: list[int] = [0] * spec.dp  # includes requests currently in PrefillPool
        self.sticky: OrderedDict[Any, int] = OrderedDict()
        self.steps = 0
        self.decode_rows_total = 0

    @property
    def load(self) -> int:
        return sum(self.assigned_inflight)

    def is_idle(self) -> bool:
        return (sum(len(g) for g in self.running) + sum(len(g) for g in self.waiting) + len(self.inbound)) == 0

    def reserve_group(self, group: int) -> None:
        self.assigned_inflight[group] += 1

    def release_group(self, group: int) -> None:
        self.assigned_inflight[group] = max(0, self.assigned_inflight[group] - 1)

    def match_group(self, affinity: Any, keys: list[int], prompt: int) -> tuple[int, int, str]:
        """Select DP group on this decode replica and return `(group, cached_tokens, reason)`."""
        if affinity is not None and affinity in self.sticky:
            g = self.sticky[affinity]
            self.sticky.move_to_end(affinity)
            depth = self.caches[g].match_depth(keys, prompt)
            return g, depth, "sticky"
        best_g, best_d = -1, 0
        for g, cache in enumerate(self.caches):
            d = cache.match_depth(keys, prompt)
            if d > best_d:
                best_d, best_g = d, g
        if best_g >= 0 and best_d > 0:
            return best_g, best_d, "prefix"
        # Least-loaded DP group counting all assigned in-flight requests (prefill + inbound + waiting + running)
        g = min(range(self.spec.dp), key=lambda i: (self.assigned_inflight[i], i))
        return g, 0, "free"

    def remember_group(self, affinity: Any, group: int) -> None:
        if affinity is None:
            return
        self.sticky[affinity] = group
        self.sticky.move_to_end(affinity)
        while len(self.sticky) > 1 << 16:
            self.sticky.popitem(last=False)

    def register_warmup_cache(self, req: _DisaggReq) -> None:
        """Record prefix blocks for a 1-token warmup/primer request that skips decode."""
        g = req.decode_group
        if self.caches[g].pin_and_insert(req.block_keys):
            self.caches[g].unpin(req.block_keys)

    def enqueue_handoff(self, req: _DisaggReq) -> None:
        was_running_or_waiting = any(self.running) or any(self.waiting)
        self.inbound.append(req)
        if not was_running_or_waiting:
            earliest = min(r.t_ready_s for r in self.inbound)
            self.clock.advance_to(earliest)

    def _admit_ready(self) -> None:
        now = self.clock.now_s
        still_inbound: list[_DisaggReq] = []
        for req in self.inbound:
            if req.t_ready_s <= now + 1e-12:
                self.waiting[req.decode_group].append(req)
            else:
                still_inbound.append(req)
        self.inbound = still_inbound

        for g in range(self.spec.dp):
            q = self.waiting[g]
            while q and len(self.running[g]) < self.spec.max_num_seqs_per_group:
                req = q[0]
                gen_blocks = (req.max_new + self.spec.block_size - 1) // self.spec.block_size
                if not self.caches[g].pin_and_insert(req.block_keys, extra_gen_blocks=gen_blocks):
                    break
                q.pop(0)
                self.running[g].append(req)

    def step(self) -> tuple[float, list[_DisaggReq], dict[str, float]]:
        self._admit_ready()
        active_groups = [g for g in range(self.spec.dp) if self.running[g]]
        if not active_groups:
            if self.inbound:
                earliest = min(r.t_ready_s for r in self.inbound)
                if earliest > self.clock.now_s:
                    self.clock.advance_to(earliest)
                self._admit_ready()
                active_groups = [g for g in range(self.spec.dp) if self.running[g]]
            if not active_groups:
                # Blocked on admission or waiting; advance 1 ms
                self.clock.advance_ms(1.0)
                return 0.0, [], {}

        total_rows = sum(len(self.running[g]) for g in active_groups)
        max_grp_rows = max(len(self.running[g]) for g in active_groups)
        max_ctx = max(r.prompt + r.n_out for g in active_groups for r in self.running[g])
        mean_ctx = int(
            sum(r.prompt + r.n_out for g in active_groups for r in self.running[g]) / max(1, total_rows)
        )

        k = self.spec.mtp_k
        summary = StepSummary(
            step_kind="verify" if k > 0 else "decode",
            groups_total=self.spec.dp,
            groups_busy=len(active_groups),
            decode_rows=total_rows,
            decode_seqs=total_rows,
            verify_blocks=total_rows if k > 0 else 0,
            draft_tokens=k,
            max_context=max_ctx,
            mean_context=mean_ctx,
            pool_role="decode",
            extra={"max_group_rows": max_grp_rows},
        )
        cost = self.cost.price_step(summary)
        dt_ms = cost.total_ms
        self.clock.advance_ms(dt_ms)
        self.steps += 1
        self.decode_rows_total += total_rows

        finished: list[_DisaggReq] = []
        now = self.clock.now_s
        for g in active_groups:
            survivors: list[_DisaggReq] = []
            for r in self.running[g]:
                if k > 0:
                    if self.spec.stochastic_mtp:
                        emitted = _sample_mtp_tokens(self.spec.al, k, self.rng)
                    else:
                        r.frac_out += self.spec.al
                        emitted = int(r.frac_out)
                        r.frac_out -= emitted
                else:
                    emitted = 1
                r.n_out = min(r.max_new, r.n_out + emitted)
                if r.n_out >= r.max_new:
                    r.last_token_s = now
                    self.caches[g].unpin(r.block_keys)
                    self.release_group(g)
                    finished.append(r)
                else:
                    survivors.append(r)
            self.running[g] = survivors

        # If decode replica became empty of running/waiting but still has future inbound handoffs,
        # advance its clock to the next handoff arrival so AgentXHarness does not spin.
        if not any(self.running) and not any(self.waiting) and self.inbound:
            self.clock.advance_to(min(r.t_ready_s for r in self.inbound))

        return dt_ms, finished, dict(cost.breakdown)


class UnifiedReplica:
    """Colocated replica supporting chunked, varlen, or coalesced-DP prefill alongside decode+MTP."""

    def __init__(
        self,
        replica_id: int,
        spec: PoolSpec,
        cost_model: StepCostModel,
        seed: int = 42,
    ) -> None:
        self.replica_id = replica_id
        self.role = "unified"
        self.spec = spec
        self.cost = cost_model
        self.clock = VirtualClock()
        self.sched = _ReplicaSchedHandle(self)
        self.rng = random.Random(seed + replica_id * 997)
        self.caches = [
            _GroupPrefixCache(spec.effective_cache_tokens_per_group, spec.block_size) for _ in range(spec.dp)
        ]
        self.prefilling: list[list[_DisaggReq]] = [[] for _ in range(spec.dp)]
        self.decoding: list[list[_DisaggReq]] = [[] for _ in range(spec.dp)]
        self.waiting: list[list[_DisaggReq]] = [[] for _ in range(spec.dp)]
        self.sticky: OrderedDict[Any, int] = OrderedDict()
        self.steps = 0
        self.prefill_steps = 0
        self.decode_steps = 0
        self.busy_dp_sum = 0
        self.packed_tokens_total = 0
        self.budget_tokens_total = 0

    @property
    def load(self) -> int:
        return (
            sum(len(g) for g in self.prefilling)
            + sum(len(g) for g in self.decoding)
            + sum(len(g) for g in self.waiting)
        )

    def is_idle(self) -> bool:
        return self.load == 0

    def match_group(self, affinity: Any, keys: list[int], prompt: int) -> tuple[int, int, str]:
        if affinity is not None and affinity in self.sticky:
            g = self.sticky[affinity]
            self.sticky.move_to_end(affinity)
            return g, self.caches[g].match_depth(keys, prompt), "sticky"
        best_g, best_d = -1, 0
        for g, cache in enumerate(self.caches):
            d = cache.match_depth(keys, prompt)
            if d > best_d:
                best_d, best_g = d, g
        if best_g >= 0 and best_d > 0:
            return best_g, best_d, "prefix"
        g = min(
            range(self.spec.dp),
            key=lambda i: (len(self.prefilling[i]) + len(self.decoding[i]) + len(self.waiting[i]), i),
        )
        return g, 0, "free"

    def remember_group(self, affinity: Any, group: int) -> None:
        if affinity is None:
            return
        self.sticky[affinity] = group
        self.sticky.move_to_end(affinity)
        while len(self.sticky) > 1 << 16:
            self.sticky.popitem(last=False)

    def arrive(self, req: _DisaggReq) -> None:
        if self.is_idle():
            self.clock.advance_to(req.arrive_s)
        self.waiting[req.decode_group].append(req)

    def _admit(self) -> None:
        for g in range(self.spec.dp):
            q = self.waiting[g]
            while q and (len(self.prefilling[g]) + len(self.decoding[g])) < self.spec.max_num_seqs_per_group:
                req = q[0]
                gen_blocks = (req.max_new + self.spec.block_size - 1) // self.spec.block_size
                if not self.caches[g].pin_and_insert(req.block_keys, extra_gen_blocks=gen_blocks):
                    break
                q.pop(0)
                self.prefilling[g].append(req)

    def step(self) -> tuple[float, list[_DisaggReq], dict[str, float]]:
        self._admit()
        now = self.clock.now_s
        dp = self.spec.dp
        t_grp = self.spec.max_prefill_tokens_per_group
        pre_groups = [g for g in range(dp) if self.prefilling[g]]
        dec_groups = [g for g in range(dp) if self.decoding[g]]

        if not pre_groups and not dec_groups:
            self.clock.advance_ms(1.0)
            return 0.0, [], {}

        # Optional coalesced-DP policy: if fewer than half the DP groups have prefill ready and
        # decode rows exist, hold prefill until either more groups accumulate or oldest waits >= coalesce_wait_ms.
        run_prefill = bool(pre_groups)
        if (
            run_prefill
            and self.spec.pack_mode == "coalesced_dp"
            and dp > 1
            and dec_groups
            and len(pre_groups) < max(2, (dp + 1) // 2)
        ):
            oldest_wait_ms = max((now - self.prefilling[g][0].arrive_s) * 1e3 for g in pre_groups)
            if oldest_wait_ms < self.spec.coalesce_wait_ms:
                run_prefill = False

        selected_pre: list[tuple[int, _DisaggReq, int]] = []
        packed_tok = 0
        groups_busy_pre = 0
        chunk_for_price = 0
        pack_eff = 1.0
        if run_prefill:
            if self.spec.pack_mode == "varlen":
                for g in pre_groups:
                    rem = t_grp
                    for r in self.prefilling[g]:
                        if rem <= 0:
                            break
                        need = max(1, (r.prompt - r.cached_tokens) - r.pre_done)
                        take = min(need, rem)
                        selected_pre.append((g, r, take))
                        rem -= take
                        packed_tok += take
                groups_busy_pre = len(pre_groups)
                chunk_for_price = t_grp
                pack_eff = packed_tok / max(1.0, float(t_grp * dp))
            else:
                for g in pre_groups:
                    r = self.prefilling[g][0]
                    need = max(1, (r.prompt - r.cached_tokens) - r.pre_done)
                    take = min(need, t_grp)
                    selected_pre.append((g, r, take))
                    packed_tok += take
                groups_busy_pre = len(pre_groups)
                chunk_for_price = max(t for _, _, t in selected_pre)
                pack_eff = packed_tok / max(1.0, float(t_grp * groups_busy_pre))

        dec_rows = sum(len(self.decoding[g]) for g in dec_groups)
        max_grp_dec = max((len(self.decoding[g]) for g in dec_groups), default=0)
        k = self.spec.mtp_k

        if selected_pre and dec_rows:
            step_kind = "mixed"
        elif selected_pre:
            step_kind = "prefill"
        else:
            step_kind = "verify" if k > 0 else "decode"

        ctxs = [r.prompt + r.n_out for g in dec_groups for r in self.decoding[g]] + [
            r.cached_tokens + r.pre_done + take for _, r, take in selected_pre
        ]
        summary = StepSummary(
            step_kind=step_kind,
            groups_total=dp,
            groups_busy=groups_busy_pre if selected_pre else max(1, len(dec_groups)),
            prefill_tokens=packed_tok,
            prefill_chunk=chunk_for_price,
            decode_rows=dec_rows,
            decode_seqs=dec_rows,
            verify_blocks=dec_rows if (dec_rows and k > 0) else 0,
            draft_tokens=k if dec_rows else 0,
            max_context=max(ctxs) if ctxs else 0,
            mean_context=int(sum(ctxs) / len(ctxs)) if ctxs else 0,
            varlen_seqs=len(selected_pre),
            pack_efficiency=pack_eff,
            pool_role="unified",
            extra={"max_group_rows": max_grp_dec},
        )
        cost = self.cost.price_step(summary)
        dt_ms = cost.total_ms
        self.clock.advance_ms(dt_ms)
        self.steps += 1
        if selected_pre:
            self.prefill_steps += 1
            self.busy_dp_sum += groups_busy_pre
            self.packed_tokens_total += packed_tok
            self.budget_tokens_total += t_grp * dp
        if dec_rows:
            self.decode_steps += 1

        finished: list[_DisaggReq] = []
        t_after = self.clock.now_s

        # Advance decode first
        for g in dec_groups:
            survivors: list[_DisaggReq] = []
            for r in self.decoding[g]:
                if k > 0:
                    if self.spec.stochastic_mtp:
                        emitted = _sample_mtp_tokens(self.spec.al, k, self.rng)
                    else:
                        r.frac_out += self.spec.al
                        emitted = int(r.frac_out)
                        r.frac_out -= emitted
                else:
                    emitted = 1
                r.n_out = min(r.max_new, r.n_out + emitted)
                if r.n_out >= r.max_new:
                    r.last_token_s = t_after
                    self.caches[g].unpin(r.block_keys)
                    finished.append(r)
                else:
                    survivors.append(r)
            self.decoding[g] = survivors

        # Advance prefill
        for g, r, take in selected_pre:
            if r.pre_start_s is None:
                r.pre_start_s = now
            r.pre_done += take
            r.pre_wall_ms += dt_ms
            if r.pre_done >= max(1, r.prompt - r.cached_tokens):
                r.first_token_s = t_after
                r.n_out = 1
                self.prefilling[g].remove(r)
                if r.max_new <= 1:
                    r.last_token_s = t_after
                    self.caches[g].unpin(r.block_keys)
                    finished.append(r)
                else:
                    self.decoding[g].append(r)

        return dt_ms, finished, dict(cost.breakdown)


class DisaggClusterRunner:
    """Multi-pool virtual-clock runner compatible with `merlin.sim.agentx_harness.AgentXHarness`.

    Supports both:
      - Disaggregated P/D (`prefill_spec` + `decode_spec` + `prefill_cost` + `decode_cost`), and
      - Unified colocated pools (`prefill_spec=None`, `decode_spec` with `role="unified"`).
    """

    def __init__(
        self,
        *,
        hw: Hardware,
        decode_spec: PoolSpec,
        decode_cost: StepCostModel,
        prefill_spec: PoolSpec | None = None,
        prefill_cost: StepCostModel | None = None,
        link: LinkSpec | None = None,
        seed: int = 42,
        memory_audit: ClusterMemoryAudit | None = None,
        shm_arena_gib: float = 0.0,
        rank_rss_gib: float | None = None,
        strict_memory: bool = True,
    ) -> None:
        self.hw = hw
        self.prefill_spec = prefill_spec
        self.decode_spec = decode_spec
        self.link = link or LinkSpec()
        self.disaggregated = prefill_spec is not None

        self.total_chips = (prefill_spec.total_chips if prefill_spec else 0) + decode_spec.total_chips
        self.memory_audit: ClusterMemoryAudit | None = memory_audit
        if self.memory_audit is None:
            specs = [s for s in (prefill_spec, decode_spec) if s is not None]
            budgets = [s.hbm_budget for s in specs if s.hbm_budget is not None]
            has_host_alloc = any(
                s.host_kv_gib_per_rank > 0.0 or s.staging_gib_per_rank > 0.0 for s in specs
            ) or shm_arena_gib > 0.0
            if budgets or has_host_alloc or self.total_chips > hw.chips:
                allocs = [
                    HostRamPoolAllocation(
                        role=s.role,
                        replicas=s.replicas,
                        ranks_per_replica=s.chips_per_replica * hw.logical_cores_per_chip,
                        host_kv_gib_per_rank=s.host_kv_gib_per_rank,
                        staging_gib_per_rank=s.staging_gib_per_rank,
                        effective_cache_factor=s.effective_cache_factor,
                        block_size=s.block_size,
                    )
                    for s in specs
                ]
                self.memory_audit = audit_cluster_memory(
                    hw,
                    hbm_budgets=budgets,
                    host_allocs=allocs,
                    chips_used=self.total_chips,
                    shm_arena_gib=shm_arena_gib,
                    rank_rss_gib=rank_rss_gib,
                )
        if strict_memory and self.memory_audit is not None and not self.memory_audit.fits:
            raise ValueError(self.memory_audit.format_summary())

        self.prefill_replicas: list[PrefillReplica] = []
        self.decode_replicas: list[DecodeReplica] = []
        self.unified_replicas: list[UnifiedReplica] = []
        self.replicas: list[Any] = []

        rid_counter = 0
        if self.disaggregated:
            assert prefill_spec is not None and prefill_cost is not None
            for _ in range(prefill_spec.replicas):
                pr = PrefillReplica(rid_counter, prefill_spec, prefill_cost, hw, self.link)
                self.prefill_replicas.append(pr)
                self.replicas.append(pr)
                rid_counter += 1
            for _ in range(decode_spec.replicas):
                dr = DecodeReplica(rid_counter, decode_spec, decode_cost, seed=seed)
                self.decode_replicas.append(dr)
                self.replicas.append(dr)
                rid_counter += 1
        else:
            for _ in range(decode_spec.replicas):
                ur = UnifiedReplica(rid_counter, decode_spec, decode_cost, seed=seed)
                self.unified_replicas.append(ur)
                self.replicas.append(ur)
                rid_counter += 1

        self.reqs: dict[int, _DisaggReq] = {}
        self.sticky_replica: OrderedDict[Any, int] = OrderedDict()
        self.breakdown_ms: dict[str, float] = {}
        self.steps: dict[str, int] = {"prefill": 0, "decode": 0, "mixed": 0}
        self.busy_s = 0.0
        self.pool_busy_s: dict[str, float] = {"prefill": 0.0, "decode": 0.0, "unified": 0.0}
        self._p2d_transfers = 0
        self._p2d_bytes_total = 0
        self._p2d_exposed_ms_total = 0.0
        self._sparse_fetch_bytes_total = 0

    def _choose_decode_target(self, affinity: Any, keys: list[int], prompt: int) -> tuple[Any, int, int, str]:
        targets = self.decode_replicas if self.disaggregated else self.unified_replicas
        if affinity is not None and affinity in self.sticky_replica:
            idx = self.sticky_replica[affinity]
            self.sticky_replica.move_to_end(affinity)
            rep = targets[idx]
            g, depth, _ = rep.match_group(affinity, keys, prompt)
            return rep, g, depth, "sticky"
        best = None
        for idx, rep in enumerate(targets):
            g, depth, why = rep.match_group(affinity, keys, prompt)
            if depth > 0 and (best is None or depth > best[2]):
                best = (idx, rep, depth, g, "prefix")
        if best is not None:
            idx, rep, depth, g, why = best
            return rep, g, depth, why
        idx, rep = min(enumerate(targets), key=lambda kv: (kv[1].load, kv[0]))
        g, depth, why = rep.match_group(affinity, keys, prompt)
        return rep, g, depth, why

    def submit(
        self,
        rid: int,
        ids: list[int],
        out: int,
        *,
        arrive_s: float,
        safe: int = 0,
        salt: Any = None,
        replica: int | None = None,
        affinity: Any = None,
    ) -> None:
        block_size = self.decode_spec.block_size
        keys = _chain_block_keys(ids, salt, block_size)
        prompt = len(ids)
        target_rep, group, cached_depth, why = self._choose_decode_target(affinity, keys, prompt)
        target_list = self.decode_replicas if self.disaggregated else self.unified_replicas
        target_idx = target_list.index(target_rep)
        if affinity is not None:
            self.sticky_replica[affinity] = target_idx
            self.sticky_replica.move_to_end(affinity)
            while len(self.sticky_replica) > 1 << 16:
                self.sticky_replica.popitem(last=False)
        target_rep.remember_group(affinity, group)

        req = _DisaggReq(
            rid=rid,
            block_keys=keys,
            prompt=prompt,
            max_new=max(1, out),
            arrive_s=arrive_s,
            affinity=affinity,
            decode_replica_id=target_rep.replica_id,
            decode_group=group,
            cached_tokens=cached_depth,
            why=why,
        )
        self.reqs[rid] = req

        if self.disaggregated:
            target_rep.reserve_group(group)
            # Route prefill to least-loaded prefill replica.
            pre_rep = min(self.prefill_replicas, key=lambda r: (r.load, r.replica_id))
            pre_rep.enqueue(req)
        else:
            target_rep.arrive(req)

    def step_replica(self, rep: Any) -> list[int]:
        dt_ms, finished_reqs, br = rep.step()
        if dt_ms > 0.0:
            self.busy_s += dt_ms / 1e3
            self.pool_busy_s[rep.role] = self.pool_busy_s.get(rep.role, 0.0) + dt_ms / 1e3
            for k, v in br.items():
                self.breakdown_ms[k] = self.breakdown_ms.get(k, 0.0) + v
            if rep.role == "prefill":
                self.steps["prefill"] += 1
            elif rep.role == "decode":
                self.steps["decode"] += 1
            else:
                has_p = any(k.startswith("prefill") for k in br)
                has_d = any(k.startswith("decode") for k in br)
                self.steps["mixed" if (has_p and has_d) else ("prefill" if has_p else "decode")] += 1

        if rep.role == "prefill":
            done_ids: list[int] = []
            for req in finished_reqs:
                self._sparse_fetch_bytes_total += req.sparse_fetch_bytes
                dec_rep = next(d for d in self.decode_replicas if d.replica_id == req.decode_replica_id)
                if req.max_new <= 1:
                    req.n_out = 1
                    req.last_token_s = req.first_token_s
                    dec_rep.register_warmup_cache(req)
                    dec_rep.release_group(req.decode_group)
                    done_ids.append(req.rid)
                else:
                    # Emit first token at prefill end, ship new KV delta + recurrent state to Decode pool.
                    req.n_out = 1
                    new_tok = max(1, req.prompt - req.cached_tokens)
                    xfer_bytes = int(new_tok * self.link.kv_bytes_per_token + self.link.state_bytes_per_req)
                    exposed_ms = self.hw.p2d_transfer_ms(
                        xfer_bytes,
                        chips_sender=rep.spec.chips_per_replica,
                        link=self.link.mode,
                        pipelined=self.link.pipelined,
                        prefill_ms=req.pre_wall_ms,
                    )
                    req.p2d_bytes = xfer_bytes
                    req.p2d_exposed_ms = exposed_ms
                    req.t_ready_s = (req.first_token_s or rep.clock.now_s) + exposed_ms / 1e3
                    self._p2d_transfers += 1
                    self._p2d_bytes_total += xfer_bytes
                    self._p2d_exposed_ms_total += exposed_ms
                    dec_rep.enqueue_handoff(req)
            return done_ids

        return [r.rid for r in finished_reqs]

    def request_record(self, rid: int) -> dict[str, Any]:
        r = self.reqs[rid]
        return {
            "cached_tokens": r.cached_tokens,
            "first_token_s": r.first_token_s,
            "last_token_s": r.last_token_s,
            "arrive_s": r.arrive_s,
            "prompt": r.prompt,
            "out": r.max_new,
            "n_out": r.n_out,
            "group": r.decode_group,
            "why": r.why,
            "p2d_exposed_ms": r.p2d_exposed_ms,
            "p2d_bytes": r.p2d_bytes,
        }

    def p2d_stats(self) -> dict[str, Any]:
        pre_packed = sum(r.packed_tokens_total for r in self.prefill_replicas) + sum(
            r.packed_tokens_total for r in self.unified_replicas
        )
        pre_budget = sum(r.budget_tokens_total for r in self.prefill_replicas) + sum(
            r.budget_tokens_total for r in self.unified_replicas
        )
        uni_pre_steps = sum(r.prefill_steps for r in self.unified_replicas)
        uni_busy_dp = sum(r.busy_dp_sum for r in self.unified_replicas)
        return {
            "disaggregated": self.disaggregated,
            "transfers": self._p2d_transfers,
            "mean_p2d_mb": (self._p2d_bytes_total / max(1, self._p2d_transfers)) / 1e6,
            "mean_p2d_exposed_ms": self._p2d_exposed_ms_total / max(1, self._p2d_transfers),
            "total_sparse_fetch_gb": self._sparse_fetch_bytes_total / 1e9,
            "prefill_pack_efficiency": pre_packed / max(1, pre_budget),
            "mean_busy_dp": (uni_busy_dp / uni_pre_steps) if uni_pre_steps else (
                self.prefill_spec.dp if self.prefill_spec else self.decode_spec.dp
            ),
        }

    def cache_stats(self) -> dict[str, Any]:
        reps = self.decode_replicas if self.disaggregated else self.unified_replicas
        caches = [c for r in reps for c in r.caches]
        return {
            "evictions": sum(c.evictions for c in caches),
            "queries": sum(c.queries for c in caches),
            "hits": sum(c.hits for c in caches),
            "used_blocks": sum(c.used_blocks for c in caches),
            "cap_blocks": sum(c.cap_blocks for c in caches),
        }
