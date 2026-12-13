"""Model-agnostic constraint-aware design-space & Pareto frontier explorer (`merlin.sim.explore`).

Given a collection of simulated `DesignPoint` results (colocated or disaggregated, varying
`(P_layout, D_layout, pack_mode, mtp_k, lanes, eff_tier)`), filters HBM-infeasible points,
extracts the exact 2D Pareto frontier (`intvty_p50` or `intvty_p90` vs `mtok_per_usd`), and
renders side-by-side cost-parity ratios against reference GPUs (H200 / B200) from `Hardware`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .hardware import Hardware


@dataclass(frozen=True)
class CacheCliffResult:
    """Joint `(cache_scale, step_scale)` stress test detecting nonlinear prefix-cache thrashing cliffs."""

    name: str
    cache_scale: float
    step_scale: float
    base_tok_s_per_chip: float
    cliff_tok_s_per_chip: float
    base_cache_hit: float
    cliff_cache_hit: float
    base_ttft_p50_s: float
    cliff_ttft_p50_s: float

    @property
    def retention_ratio(self) -> float:
        return self.cliff_tok_s_per_chip / max(1e-9, self.base_tok_s_per_chip)

    @property
    def hit_drop(self) -> float:
        return self.base_cache_hit - self.cliff_cache_hit

    @property
    def is_cliff(self) -> bool:
        """True when throughput drops faster than linear `1 / step_scale` (retention < 0.65 at 1.3x step)."""
        return self.retention_ratio < 0.65

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "retention_ratio": round(self.retention_ratio, 4),
            "hit_drop": round(self.hit_drop, 4),
            "is_cliff": self.is_cliff,
        }


@dataclass(frozen=True)
class DesignPoint:
    """Standardized evaluation result of one candidate serving architecture."""

    name: str
    disaggregated: bool
    pack_mode: str
    chips: int
    lanes: int
    mtp_k: int
    eff_tier: str
    fits_hbm: bool
    total_tok_s_per_chip: float
    mtok_per_usd: float
    intvty_p50: float
    intvty_p90: float
    ttft_p50_s: float
    cache_hit: float
    prefill_pool_util: float = 0.0
    decode_pool_util: float = 0.0
    prefill_pack_eff: float = 1.0
    mean_p2d_exposed_ms: float = 0.0
    fits_host_ram: bool = True
    cliff_retention: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        return self.fits_hbm and self.fits_host_ram

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def pareto_frontier(
    points: list[DesignPoint],
    *,
    x_attr: str = "intvty_p50",
    y_attr: str = "mtok_per_usd",
) -> list[DesignPoint]:
    """Return non-dominated feasible points maximizing both `x_attr` (interactivity) and `y_attr` (Mtok/$)."""
    feasible = [p for p in points if p.feasible and getattr(p, y_attr) > 0 and getattr(p, x_attr) > 0]
    # Sort descending by y_attr (tie-break descending by x_attr), sweep keeping strictly increasing x_attr.
    ordered = sorted(feasible, key=lambda p: (-getattr(p, y_attr), -getattr(p, x_attr)))
    frontier: list[DesignPoint] = []
    best_x = -1.0
    for pt in ordered:
        x = getattr(pt, x_attr)
        if x > best_x:
            frontier.append(pt)
            best_x = x
    return sorted(frontier, key=lambda p: getattr(p, x_attr))


def reference_gpu_targets(hw: Hardware) -> dict[str, dict[str, float]]:
    """Compute equivalent `tok_s_per_chip` and `mtok_per_usd` parity targets for each reference GPU point."""
    out: dict[str, dict[str, float]] = {}
    for gpu_name, spec in (hw.reference_gpus or {}).items():
        price = float(spec.get("usd_per_chip_hour", 0.0))
        if price <= 0:
            continue
        for pt_name, vals in (spec.get("agentx_points") or {}).items():
            tps = float(vals["tok_s_per_chip"])
            mtok = tps * 3600.0 / price / 1e6
            eq_tps = tps * (hw.usd_per_chip_hour / price) if hw.usd_per_chip_hour > 0 else 0.0
            out[f"{gpu_name}:{pt_name}"] = {
                "gpu_tok_s_per_chip": tps,
                "mtok_per_usd": mtok,
                "trn_parity_tok_s_per_chip": eq_tps,
                "p50": float(vals.get("p50", 0.0)),
                "p90": float(vals.get("p90", 0.0)),
            }
    return out


def format_pareto_table(
    points: list[DesignPoint],
    hw: Hardware,
    *,
    frontier_only: bool = False,
    x_attr: str = "intvty_p50",
) -> str:
    """Format a compact ASCII comparison table with H200-C24 / H200-C64 cost-parity ratios."""
    front_names = {
        (p.name, p.lanes, p.mtp_k, p.eff_tier)
        for p in pareto_frontier(points, x_attr=x_attr, y_attr="mtok_per_usd")
    }
    rows = [p for p in points if not frontier_only or (p.name, p.lanes, p.mtp_k, p.eff_tier) in front_names]
    refs = reference_gpu_targets(hw)
    h200_c24_mtok = refs.get("h200_fp8:c24", {}).get("mtok_per_usd", 160.7)
    h200_c64_mtok = refs.get("h200_fp8:c64", {}).get("mtok_per_usd", 221.2)

    show_cliff = any(p.cliff_retention is not None for p in rows)
    hdr = (
        f"{'*':1s} {'Design':34s} {'Ch':>2s} {'C':>3s} {'k':>1s} {'Tier':12s} | "
        f"{'t/s/c':>6s} {'Mtok/$':>6s} {'vsC24':>5s} {'vsC64':>5s} | {'p50':>5s} {'p90':>5s} {'TTFT':>5s} | {'Hit':>4s} {'Pack':>4s}"
        + (" | Cliff" if show_cliff else "")
    )
    width = 132 if show_cliff else 124
    lines = [hdr, "-" * width]
    for p in sorted(rows, key=lambda x: (-x.mtok_per_usd, -x.intvty_p50)):
        star = "*" if (p.name, p.lanes, p.mtp_k, p.eff_tier) in front_names else " "
        if not p.fits_hbm:
            lines.append(f"{'X':1s} {p.name:34s} {p.chips:2d} {p.lanes:3d} {p.mtp_k:1d} {p.eff_tier:12s} | OOM / HBM INFEASIBLE")
            continue
        if not p.fits_host_ram:
            lines.append(f"{'X':1s} {p.name:34s} {p.chips:2d} {p.lanes:3d} {p.mtp_k:1d} {p.eff_tier:12s} | OOM / HOST RAM INFEASIBLE")
            continue
        cliff_s = (
            f" | {p.cliff_retention * 100:4.0f}%"
            if (show_cliff and p.cliff_retention is not None)
            else (" |   n/a" if show_cliff else "")
        )
        lines.append(
            f"{star:1s} {p.name:34s} {p.chips:2d} {p.lanes:3d} {p.mtp_k:1d} {p.eff_tier:12s} | "
            f"{p.total_tok_s_per_chip:6.0f} {p.mtok_per_usd:6.1f} {p.mtok_per_usd / h200_c24_mtok:4.2f}x {p.mtok_per_usd / h200_c64_mtok:4.2f}x | "
            f"{p.intvty_p50:5.1f} {p.intvty_p90:5.1f} {p.ttft_p50_s:4.1f}s | {p.cache_hit * 100:3.0f}% {p.prefill_pack_eff * 100:3.0f}%"
            + cliff_s
        )
    if refs:
        lines.append("-" * width)
        for label, r in refs.items():
            lines.append(
                f"R {label:34s}  -   - - {'reference':12s} | "
                f"{r['trn_parity_tok_s_per_chip']:6.0f} {r['mtok_per_usd']:6.1f}  (GPU {r['gpu_tok_s_per_chip']:6.0f} t/s/GPU, p50={r['p50']:.0f}, p90={r['p90']:.0f})"
            )
    return "\n".join(lines)


def write_explore_report(path: Path | str, points: list[DesignPoint], hw: Hardware) -> None:
    front = pareto_frontier(points)
    payload = {
        "hardware": hw.name,
        "usd_per_chip_hour": hw.usd_per_chip_hour,
        "reference_gpus": reference_gpu_targets(hw),
        "pareto_frontier": [p.to_dict() for p in front],
        "all_points": [p.to_dict() for p in points],
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
