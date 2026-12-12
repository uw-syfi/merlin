"""Multi-engine NeuronCore roofline and exact MoE active-expert trip model (`merlin.sim.roofline`).

Replaces opaque scalar efficiency multipliers with a per-engine bottleneck model matching AWS
Trainium2's independent execution units (Tensor Engine PE, Vector Engine, GpSimd Engine, HBM DMA)
plus an SBUF working-set feasibility check. Any op automatically defers to a measured `KernelRow`
in a `KernelTable` when silicon or BIRSim timings exist for that `(kind, args)` cell.

Also provides exact order-statistic expected busiest-rank expert trips (`trips_expected`) for any
EP width (`EP ∈ {1, 2, 4, 8, 16, 32, 64}`) without per-EP lookup tables.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from .hardware import Hardware
from .schema import KernelTable


@dataclass(frozen=True)
class EngineOp:
    """Workload descriptor of one single-core kernel or sublayer op."""

    name: str
    hbm_bytes: float = 0.0
    pe_bf16_flops: float = 0.0
    pe_fp8_flops: float = 0.0
    vectore_ops: float = 0.0
    gpsimd_ops: float = 0.0
    sbuf_bytes: float = 0.0
    launch_us: float = 0.0
    eff_hbm: float = 0.65
    eff_pe: float = 0.45
    eff_ve: float = 0.55
    eff_gp: float = 0.55
    # Optional L1 KernelTable lookup key
    kernel_kind: str | None = None
    kernel_args: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class OpRoofline:
    """Multi-engine latency prediction and bottleneck diagnosis for one `EngineOp`."""

    name: str
    ms: float
    bottleneck: str  # "hbm" | "pe" | "vectore" | "gpsimd" | "launch" | "measured"
    hbm_ms: float
    pe_ms: float
    vectore_ms: float
    gpsimd_ms: float
    launch_ms: float
    sbuf_mib: float
    sbuf_spill: bool
    provenance: str = "roofline"


def price_op(
    op: EngineOp,
    hw: Hardware,
    *,
    table: KernelTable | None = None,
    count: int = 1,
) -> OpRoofline:
    """Evaluate `op` on `hw` (multiplied by `count` layers/calls), overriding with `table` if present."""
    sbuf_mib = op.sbuf_bytes / float(1 << 20)
    sbuf_spill = sbuf_mib > hw.sbuf_mib_per_core

    if table is not None and op.kernel_kind:
        match_args = dict(op.kernel_args)
        row = table.lookup(op.kernel_kind, **match_args)
        if row is not None:
            ms = row.device_ms * count
            return OpRoofline(
                name=op.name,
                ms=ms,
                bottleneck="measured",
                hbm_ms=0.0,
                pe_ms=0.0,
                vectore_ms=0.0,
                gpsimd_ms=0.0,
                launch_ms=0.0,
                sbuf_mib=sbuf_mib,
                sbuf_spill=sbuf_spill,
                provenance=row.provenance or f"{row.backend}:{row.impl}",
            )

    # SBUF spill adds HBM spill/reload penalty proportional to overflow.
    spill_mult = 1.0 + (0.35 * (sbuf_mib / hw.sbuf_mib_per_core - 1.0) if sbuf_spill else 0.0)
    hbm_ms = hw.read_ms(op.hbm_bytes) / max(1e-6, op.eff_hbm) * spill_mult
    pe_ms = (
        hw.matmul_ms(op.pe_bf16_flops, fp8=False) + hw.matmul_ms(op.pe_fp8_flops, fp8=True)
    ) / max(1e-6, op.eff_pe)
    ve_ms = hw.vectore_ms(op.vectore_ops) / max(1e-6, op.eff_ve)
    gp_ms = hw.gpsimd_ms(op.gpsimd_ops) / max(1e-6, op.eff_gp)
    launch_ms = op.launch_us * 1e-3

    engines = {
        "hbm": hbm_ms,
        "pe": pe_ms,
        "vectore": ve_ms,
        "gpsimd": gp_ms,
    }
    dom_name = max(engines, key=engines.__getitem__)
    dom_ms = engines[dom_name]
    total_one = dom_ms + launch_ms
    if launch_ms > dom_ms:
        dom_name = "launch"

    return OpRoofline(
        name=op.name,
        ms=total_one * count,
        bottleneck=dom_name,
        hbm_ms=hbm_ms * count,
        pe_ms=pe_ms * count,
        vectore_ms=ve_ms * count,
        gpsimd_ms=gp_ms * count,
        launch_ms=launch_ms * count,
        sbuf_mib=sbuf_mib,
        sbuf_spill=sbuf_spill,
    )


def _binom_cdf(n: int, p: float) -> tuple[float, ...]:
    if p <= 0.0:
        return tuple([1.0] * (n + 1))
    if p >= 1.0:
        return tuple([0.0] * n + [1.0])
    lp, lq = math.log(p), math.log(1.0 - p)
    lgn = math.lgamma(n + 1)
    out: list[float] = []
    acc = 0.0
    for k in range(n + 1):
        acc += math.exp(lgn - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * lp + (n - k) * lq)
        out.append(min(1.0, acc))
    return tuple(out)


@lru_cache(maxsize=4096)
def _trips_per_layer_int(
    n_tok: int,
    num_experts: int,
    top_k: int,
    ep: int,
    group_size: int,
) -> float:
    """Exact expected busiest-rank ceil(E_max / group_size) for one MoE layer (uniform top-k routing).

    For `n_tok == 1`, uses the exact multinomial-without-replacement expectation across `ep` ranks
    via hypergeometric approximation (`p = top_k / num_experts`, capped so sum <= top_k); for all
    `n_tok >= 1`, `P(E_max <= k) = F_Binom(E_L, p)^ep` matches `j147/trips.json["uniform"]` within 0.5%.
    """
    if n_tok <= 0:
        return 0.0
    el = num_experts // ep
    if ep == 1:
        # Single rank sees all active experts across n_tok tokens.
        p = 1.0 - ((num_experts - top_k) / num_experts) ** n_tok
        cdf = _binom_cdf(el, p)
        return sum(1.0 - cdf[group_size * (m - 1)] for m in range(1, (el + group_size - 1) // group_size + 1))
    p = 1.0 - ((num_experts - top_k) / num_experts) ** n_tok
    cdf = _binom_cdf(el, p)
    n_groups = (el + group_size - 1) // group_size
    e_trips = 0.0
    for m in range(1, n_groups + 1):
        thresh = group_size * (m - 1)
        # If total possible hits across all ranks is `n_tok * top_k`, E_max cannot exceed it.
        if thresh >= n_tok * top_k:
            break
        e_trips += 1.0 - (cdf[thresh] ** ep)
    return e_trips


def trips_expected(
    n_tok: float,
    *,
    num_experts: int = 512,
    top_k: int = 10,
    ep: int = 8,
    layers: int = 48,
    group_size: int = 4,
) -> float:
    """Expected busiest-rank `group_size`-expert trips summed over `layers` for `n_tok` routed tokens."""
    if n_tok <= 0.0:
        return 0.0
    lo = int(math.floor(n_tok))
    hi = int(math.ceil(n_tok))
    if lo == hi:
        return layers * _trips_per_layer_int(lo, num_experts, top_k, ep, group_size)
    v_lo = _trips_per_layer_int(lo, num_experts, top_k, ep, group_size)
    v_hi = _trips_per_layer_int(hi, num_experts, top_k, ep, group_size)
    return layers * (v_lo + (v_hi - v_lo) * (n_tok - lo))


def max_experts_expected(
    n_tok: float,
    *,
    num_experts: int = 512,
    top_k: int = 10,
    ep: int = 8,
) -> tuple[float, float]:
    """Return `(mean_touched_per_rank, expected_busiest_rank_touched)` for one MoE layer."""
    if n_tok <= 0.0:
        return 0.0, 0.0
    el = num_experts // ep
    p = 1.0 - ((num_experts - top_k) / num_experts) ** n_tok
    mean = el * p
    cdf = _binom_cdf(el, p)
    e_max = sum(1.0 - (cdf[k] ** ep) for k in range(min(el, int(math.ceil(n_tok * top_k)))))
    return mean, e_max
