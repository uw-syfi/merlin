"""Machine-wide HBM and Host-RAM conservation guardrails for Merlin simulators (`merlin.sim.memory`).

Prevents silent memory-capacity drift between analytical/trace simulators and real serving
profiles (such as per-pool host tiers exceeding the node's PSS cap, omitting rank RSS /
P->D shm arenas / state snapshots, or overstating usable per-core HBM).

Pure Python (no PyTorch / Neuron SDK imports). Model-agnostic across Qwen, GLM, and Ergo.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .hardware import Hardware

GIB = float(1 << 30)


@dataclass(frozen=True)
class CoreHbmBudget:
    """Explicit per-logical-core HBM conservation accounting for one serving pool."""

    role: str  # "prefill" | "decode" | "unified"
    chips_per_replica: int
    replicas: int
    dp: int
    usable_hbm_gib: float
    weights_gib: float
    state_slots_gib: float
    runtime_workspace_gib: float
    kv_pool_gib: float
    kv_bytes_per_token_per_core: float
    kv_tokens_per_group: int
    min_kv_tokens_per_group: int = 65_536
    block_size: int = 32
    effective_cache_factor: float = 1.0

    @property
    def total_chips(self) -> int:
        return self.chips_per_replica * self.replicas

    @property
    def used_gib(self) -> float:
        return self.weights_gib + self.state_slots_gib + self.runtime_workspace_gib + self.kv_pool_gib

    @property
    def free_gib(self) -> float:
        return self.usable_hbm_gib - self.used_gib

    @property
    def effective_kv_tokens_per_group(self) -> int:
        eff = int(max(0.0, self.kv_tokens_per_group * self.effective_cache_factor))
        return (eff // self.block_size) * self.block_size

    @property
    def fits(self) -> bool:
        return self.free_gib >= -1e-6 and self.kv_tokens_per_group >= self.min_kv_tokens_per_group

    def violations(self) -> list[str]:
        errs: list[str] = []
        if self.free_gib < -1e-6:
            errs.append(
                f"{self.role} HBM overflow: used {self.used_gib:.2f} GiB/core > "
                f"usable {self.usable_hbm_gib:.2f} GiB/core "
                f"(weights={self.weights_gib:.2f}, state={self.state_slots_gib:.2f}, "
                f"runtime_ws={self.runtime_workspace_gib:.2f}, kv={self.kv_pool_gib:.2f})"
            )
        if self.kv_tokens_per_group < self.min_kv_tokens_per_group:
            errs.append(
                f"{self.role} HBM KV pool too small: {self.kv_tokens_per_group:,} tok/group < "
                f"minimum {self.min_kv_tokens_per_group:,}"
            )
        if not (0.0 < self.effective_cache_factor <= 1.0):
            errs.append(
                f"{self.role} invalid effective_cache_factor={self.effective_cache_factor} (must be in (0, 1])"
            )
        return errs

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "total_chips": self.total_chips,
            "usable_hbm_gib": round(self.usable_hbm_gib, 3),
            "weights_gib": round(self.weights_gib, 3),
            "state_slots_gib": round(self.state_slots_gib, 3),
            "runtime_workspace_gib": round(self.runtime_workspace_gib, 3),
            "kv_pool_gib": round(self.kv_pool_gib, 3),
            "free_gib": round(self.free_gib, 3),
            "kv_tokens_per_group": self.kv_tokens_per_group,
            "effective_kv_tokens_per_group": self.effective_kv_tokens_per_group,
            "effective_cache_factor": self.effective_cache_factor,
            "fits": self.fits,
        }


@dataclass(frozen=True)
class HostRamPoolAllocation:
    """Host DRAM consumption of one serving pool's rank processes, host KV tier, and staging buffers."""

    role: str
    replicas: int
    ranks_per_replica: int
    host_kv_gib_per_rank: float = 0.0
    kv_bytes_per_token_per_rank: float = 0.0
    staging_gib_per_rank: float = 0.0
    # Optional snapshot overhead accounting (e.g., recurrent GDN/KDA state snapshots per session)
    snapshot_bytes_per_session_per_rank: float = 0.0
    snapshots_per_session: float = 1.0
    mean_session_tokens: float = 65_536.0
    effective_cache_factor: float = 0.80
    block_size: int = 32

    @property
    def total_ranks(self) -> int:
        return self.replicas * self.ranks_per_replica

    @property
    def total_host_kv_gib(self) -> float:
        return self.total_ranks * self.host_kv_gib_per_rank

    @property
    def total_staging_gib(self) -> float:
        return self.total_ranks * self.staging_gib_per_rank

    def effective_tokens_per_rank(self) -> int:
        """Usable cached tokens per rank after snapshot overhead and `effective_cache_factor` derating."""
        if self.host_kv_gib_per_rank <= 0.0 or self.kv_bytes_per_token_per_rank <= 0.0:
            return 0
        snap_per_tok = 0.0
        if self.snapshot_bytes_per_session_per_rank > 0.0 and self.mean_session_tokens > 0.0:
            snap_per_tok = (
                self.snapshot_bytes_per_session_per_rank * max(0.0, self.snapshots_per_session)
            ) / self.mean_session_tokens
        eff_bytes_per_tok = self.kv_bytes_per_token_per_rank + snap_per_tok
        raw_tokens = (self.host_kv_gib_per_rank * GIB) / eff_bytes_per_tok
        eff_tokens = int(max(0.0, raw_tokens * self.effective_cache_factor))
        return (eff_tokens // self.block_size) * self.block_size

    def effective_tokens_per_replica(self, tp: int) -> int:
        """Total effective host-tier tokens stored across one replica's DP groups (`tp` ranks per group)."""
        if tp <= 0:
            return 0
        # Within a TP group, KV is sharded across `tp` ranks, so `tp` ranks together hold `tp * tok_per_rank`
        # bytes of KV, i.e. `effective_tokens_per_rank()` per TP group (since kv_bytes_per_token_per_rank is already /tp).
        groups = max(1, self.ranks_per_replica // tp)
        return groups * self.effective_tokens_per_rank()


@dataclass(frozen=True)
class ClusterMemoryAudit:
    """Machine-wide conservation audit across chips, per-core HBM, and host DRAM/PSS."""

    hardware: str
    chips_used: int
    chips_cap: int
    hbm_budgets: tuple[CoreHbmBudget, ...]
    host_cap_gib: float
    host_kv_gib: float
    shm_arena_gib: float
    staging_gib: float
    rank_rss_total_gib: float
    supervisor_rss_gib: float
    total_ranks: int
    violations: tuple[str, ...] = field(default_factory=tuple)

    @property
    def host_used_gib(self) -> float:
        return (
            self.host_kv_gib
            + self.shm_arena_gib
            + self.staging_gib
            + self.rank_rss_total_gib
            + self.supervisor_rss_gib
        )

    @property
    def host_headroom_gib(self) -> float:
        return self.host_cap_gib - self.host_used_gib

    @property
    def fits_chips(self) -> bool:
        return self.chips_used <= self.chips_cap

    @property
    def fits_hbm(self) -> bool:
        return all(b.fits for b in self.hbm_budgets)

    @property
    def fits_host_ram(self) -> bool:
        return self.host_headroom_gib >= -1e-6

    @property
    def fits(self) -> bool:
        return self.fits_chips and self.fits_hbm and self.fits_host_ram and not self.violations

    def to_dict(self) -> dict[str, Any]:
        return {
            "hardware": self.hardware,
            "chips_used": self.chips_used,
            "chips_cap": self.chips_cap,
            "fits_chips": self.fits_chips,
            "fits_hbm": self.fits_hbm,
            "fits_host_ram": self.fits_host_ram,
            "fits": self.fits,
            "host_cap_gib": round(self.host_cap_gib, 2),
            "host_used_gib": round(self.host_used_gib, 2),
            "host_headroom_gib": round(self.host_headroom_gib, 2),
            "host_breakdown_gib": {
                "host_kv": round(self.host_kv_gib, 2),
                "shm_arena": round(self.shm_arena_gib, 2),
                "staging": round(self.staging_gib, 2),
                "rank_rss": round(self.rank_rss_total_gib, 2),
                "supervisor_rss": round(self.supervisor_rss_gib, 2),
            },
            "hbm_budgets": [b.to_dict() for b in self.hbm_budgets],
            "violations": list(self.violations),
        }

    def format_summary(self) -> str:
        status = "PASS" if self.fits else "FAIL"
        lines = [
            f"ClusterMemoryAudit [{status}] on {self.hardware}: "
            f"chips={self.chips_used}/{self.chips_cap}, "
            f"host={self.host_used_gib:.1f}/{self.host_cap_gib:.1f} GiB "
            f"(kv={self.host_kv_gib:.1f}, arena={self.shm_arena_gib:.1f}, "
            f"staging={self.staging_gib:.1f}, rss={self.rank_rss_total_gib:.1f}+{self.supervisor_rss_gib:.1f}, "
            f"headroom={self.host_headroom_gib:.1f} GiB)"
        ]
        for b in self.hbm_budgets:
            lines.append(
                f"  HBM[{b.role}]: {b.used_gib:.2f}/{b.usable_hbm_gib:.2f} GiB/core "
                f"(w={b.weights_gib:.2f}, st={b.state_slots_gib:.2f}, ws={b.runtime_workspace_gib:.2f}, "
                f"kv={b.kv_pool_gib:.2f} -> {b.kv_tokens_per_group:,} tok/grp, eff={b.effective_kv_tokens_per_group:,})"
            )
        for v in self.violations:
            lines.append(f"  VIOLATION: {v}")
        return "\n".join(lines)


def audit_cluster_memory(
    hw: Hardware,
    *,
    hbm_budgets: list[CoreHbmBudget] | tuple[CoreHbmBudget, ...] = (),
    host_allocs: list[HostRamPoolAllocation] | tuple[HostRamPoolAllocation, ...] = (),
    chips_used: int | None = None,
    shm_arena_gib: float = 0.0,
    rank_rss_gib: float | None = None,
    supervisor_rss_gib: float = 4.0,
    host_cap_gib: float | None = None,
) -> ClusterMemoryAudit:
    """Evaluate machine-wide chip, HBM, and Host RAM/PSS conservation laws."""
    budgets = tuple(hbm_budgets)
    allocs = tuple(host_allocs)
    if chips_used is None:
        chips_used = sum(b.total_chips for b in budgets)
        if chips_used == 0 and allocs:
            chips_used = sum(a.total_ranks for a in allocs) // max(1, hw.logical_cores_per_chip)

    total_ranks = (
        sum(a.total_ranks for a in allocs)
        if allocs
        else chips_used * hw.logical_cores_per_chip
    )
    rss_per_rank = hw.default_rank_rss_gib if rank_rss_gib is None else rank_rss_gib
    if host_cap_gib is None:
        cap = hw.host_pss_cap_gib if hw.host_pss_cap_gib > 0.0 else 0.85 * hw.host_dram_gib
    else:
        cap = host_cap_gib

    host_kv = sum(a.total_host_kv_gib for a in allocs)
    staging = sum(a.total_staging_gib for a in allocs)
    rank_rss_total = total_ranks * max(0.0, rss_per_rank)

    violations: list[str] = []
    if chips_used > hw.chips:
        violations.append(f"Chip count overflow: {chips_used} chips requested > {hw.chips} on {hw.name}")
    for b in budgets:
        violations.extend(b.violations())
    for a in allocs:
        if a.host_kv_gib_per_rank < 0.0 or a.staging_gib_per_rank < 0.0:
            violations.append(f"{a.role} negative host allocation")
        if not (0.0 < a.effective_cache_factor <= 1.0):
            violations.append(f"{a.role} invalid host effective_cache_factor={a.effective_cache_factor}")
    if shm_arena_gib < 0.0:
        violations.append(f"Negative shm_arena_gib={shm_arena_gib}")

    host_used = host_kv + shm_arena_gib + staging + rank_rss_total + supervisor_rss_gib
    if host_used > cap + 1e-6:
        violations.append(
            f"Host RAM / PSS overflow: {host_used:.1f} GiB > cap {cap:.1f} GiB "
            f"(host_kv={host_kv:.1f}, shm_arena={shm_arena_gib:.1f}, staging={staging:.1f}, "
            f"rank_rss={rank_rss_total:.1f} [{total_ranks} ranks x {rss_per_rank:.2f} GiB], "
            f"supervisor={supervisor_rss_gib:.1f})"
        )

    return ClusterMemoryAudit(
        hardware=hw.name,
        chips_used=chips_used,
        chips_cap=hw.chips,
        hbm_budgets=budgets,
        host_cap_gib=cap,
        host_kv_gib=host_kv,
        shm_arena_gib=shm_arena_gib,
        staging_gib=staging,
        rank_rss_total_gib=rank_rss_total,
        supervisor_rss_gib=supervisor_rss_gib,
        total_ranks=total_ranks,
        violations=tuple(violations),
    )


def check_cluster_memory(
    hw: Hardware,
    *,
    strict: bool = True,
    **kwargs: Any,
) -> ClusterMemoryAudit:
    """Run `audit_cluster_memory` and raise `ValueError` when `strict=True` and any law is violated."""
    audit = audit_cluster_memory(hw, **kwargs)
    if strict and not audit.fits:
        raise ValueError(audit.format_summary())
    return audit


def diff_served_capacities(
    sim_caps: dict[str, float],
    served_caps: dict[str, float],
    *,
    max_rel_diff: float = 0.10,
) -> list[str]:
    """Compare simulator capacities against served-profile capacities and flag drift > `max_rel_diff`.

    Example keys: `prefill_hbm_tokens_per_group`, `decode_hbm_tokens_per_group`,
    `prefill_host_gib_per_rank`, `shm_arena_gib`, `decode_max_seqs`.
    """
    mismatches: list[str] = []
    for key in sorted(set(sim_caps) & set(served_caps)):
        sim_v = float(sim_caps[key])
        srv_v = float(served_caps[key])
        denom = max(abs(srv_v), 1e-9)
        rel = abs(sim_v - srv_v) / denom
        if rel > max_rel_diff:
            mismatches.append(
                f"{key}: sim={sim_v:g} vs served={srv_v:g} (drift={rel * 100:.1f}% > {max_rel_diff * 100:.0f}%)"
            )
    return mismatches
