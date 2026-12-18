"""Hardware constants of an instance (merlin/sim/fabrics/<name>_hw.json) for model-stack cost models: HBM capacity and
bandwidth, peak matmul rates, the host tier, a collective latency / bandwidth model and the price. Constants live in
the JSON, with their provenance, never in a cost model's code."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

FABRICS = Path(__file__).resolve().parent / "fabrics"


@dataclass(frozen=True)
class Hardware:
    name: str
    chips: int
    logical_cores_per_chip: int
    logical_cores: int
    hbm_gib_per_core: float
    hbm_gbs_per_core: float
    bf16_tflops_per_core: float
    fp8_tflops_per_core: float
    host_dram_gib: float
    host_fill_gbs_per_rank: float
    host_spill_gbs_per_rank: float
    host_pss_cap_gib: float = 0.0
    default_rank_rss_gib: float = 6.5
    collective_alpha_us: dict = field(default_factory=dict)
    collective_beta_gbs: float = 0.0
    usd_per_chip_hour: float = 0.0
    hbm_gib_physical_per_core: float = 24.0
    vectore_tflops_per_core: float = 4.2
    gpsimd_tflops_per_core: float = 2.1
    sbuf_mib_per_core: float = 24.0
    p2d_link_gbs_per_chip: float = 200.0
    p2d_host_gbs_per_chip: float = 25.0
    p2d_latency_ms: float = 0.15
    reference_gpus: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    def read_ms(self, nbytes: float) -> float:
        """HBM streaming time of `nbytes` on one logical core."""
        return nbytes / (self.hbm_gbs_per_core * 1e9) * 1e3

    def matmul_ms(self, flops: float, *, fp8: bool = False) -> float:
        """Peak-rate time of `flops` on one logical core (BF16, or FP8 operands)."""
        rate = self.fp8_tflops_per_core if fp8 else self.bf16_tflops_per_core
        return flops / (rate * 1e12) * 1e3

    def collective_ms(self, ranks: int, nbytes: float = 0.0, *, span: str = "log") -> float:
        """One in-graph collective over `ranks` contiguous ranks moving `nbytes` per rank: alpha + bytes / beta.

        alpha grows with the group's span: "log" = a0 + per_log2_ranks * log2(ranks) (a tree / recursive schedule),
        "linear" = lin_a0 + lin_per_chip * chips spanned (a ring over the chips); a group within one chip
        (ranks <= cores per chip) takes on_chip_factor of it and on_chip_beta_gbs."""
        if ranks <= 1:
            return 0.0
        a = self.collective_alpha_us
        on_chip = ranks <= self.logical_cores_per_chip
        if span in ("measured", "bound"):
            alpha_us = self.measured_alpha_us(ranks)
            on_chip = False  # the table already holds the within-chip point
        elif span == "linear":
            alpha_us = a.get("lin_a0", 0.0) + a.get("lin_per_chip", 0.0) * max(1.0, ranks / self.logical_cores_per_chip)
        else:
            alpha_us = a.get("a0", 0.0) + a.get("per_log2_ranks", 0.0) * math.log2(ranks)
        beta = self.collective_beta_gbs
        if on_chip:
            alpha_us *= a.get("on_chip_factor", 1.0)
            beta = a.get("on_chip_beta_gbs", beta)
        frac = (ranks - 1) / ranks
        return alpha_us * 1e-3 + nbytes * frac / (beta * 1e9) * 1e3

    def measured_alpha_us(self, ranks: int) -> float:
        """Latency (us) of one collective over `ranks` from the measured table (fabrics/trn2_48xl.jsonl, launch
        and bandwidth parts removed), interpolated in log2(ranks); below the smallest point it scales with log2."""
        tab = sorted((int(k), v) for k, v in self.collective_alpha_us.get("measured_us", {}).items())
        if not tab or ranks <= 1:
            return 0.0
        x = math.log2(ranks)
        (r0, a0), (r1, a1) = tab[0], tab[-1]
        if ranks <= r0:
            return a0 * x / math.log2(r0)
        for (ra, aa), (rb, ab) in zip(tab, tab[1:]):
            if ranks <= rb:
                f = (x - math.log2(ra)) / (math.log2(rb) - math.log2(ra))
                return aa + f * (ab - aa)
        return a1 + (a1 - tab[-2][1]) * (x - math.log2(r1)) / (math.log2(r1) - math.log2(tab[-2][0]))

    def tok_per_usd_m(self, tok_s_per_chip: float) -> float:
        """Million tokens per dollar at `tok_s_per_chip`."""
        return tok_s_per_chip * 3600.0 / self.usd_per_chip_hour / 1e6

    def vectore_ms(self, ops: float) -> float:
        """Peak-rate Vector Engine time of `ops` on one logical core."""
        if ops <= 0.0 or self.vectore_tflops_per_core <= 0.0:
            return 0.0
        return ops / (self.vectore_tflops_per_core * 1e12) * 1e3

    def gpsimd_ms(self, ops: float) -> float:
        """Peak-rate GpSimd Engine time of `ops` on one logical core."""
        if ops <= 0.0 or self.gpsimd_tflops_per_core <= 0.0:
            return 0.0
        return ops / (self.gpsimd_tflops_per_core * 1e12) * 1e3

    def ep_all_to_all_ms(
        self,
        ep_ranks: int,
        tokens_per_rank: float,
        token_bytes: int,
        top_k: int,
        *,
        dedup: bool = True,
        span: str = "log",
    ) -> float:
        """One EP dispatch or combine all-to-all across `ep_ranks` (alpha + remote payload / beta).

        With `dedup=True` (token deduplication per destination chip), a token routed to multiple
        experts on the same remote chip is sent once across NeuronLink instead of `top_k` times:
        E[remote chips hit] = (C - 1) * (1 - ((C - 1) / C)^top_k) for C chips spanned.
        """
        if ep_ranks <= 1 or tokens_per_rank <= 0.0:
            return 0.0
        chips = max(1, ep_ranks // self.logical_cores_per_chip)
        if ep_ranks <= self.logical_cores_per_chip:
            # Intra-chip EP: all cores on one chip.
            remote_mult = (ep_ranks - 1) / ep_ranks * (
                1.0 if not dedup else min(float(top_k), (ep_ranks - 1) * (1.0 - ((ep_ranks - 1) / ep_ranks) ** top_k))
            )
            payload = tokens_per_rank * token_bytes * (remote_mult if dedup else top_k * (ep_ranks - 1) / ep_ranks)
            return self.collective_ms(ep_ranks, payload, span=span)
        if dedup:
            remote_chips = (chips - 1) * (1.0 - ((chips - 1) / chips) ** top_k)
            payload = tokens_per_rank * token_bytes * remote_chips
        else:
            payload = tokens_per_rank * token_bytes * top_k * (ep_ranks - 1) / ep_ranks
        # One all-to-all pays latency of `ep_ranks` plus payload / link bandwidth per core.
        alpha_ms = self.collective_ms(ep_ranks, 0.0, span=span)
        beta_ms = payload / (self.collective_beta_gbs * 1e9) * 1e3
        return alpha_ms + beta_ms

    def p2d_transfer_ms(
        self,
        nbytes: float,
        *,
        chips_sender: int = 1,
        link: str = "neuronlink",
        pipelined: bool = True,
        prefill_ms: float = 0.0,
    ) -> float:
        """Exposed P->D KV+state handoff latency (ms) for `nbytes` shipped from a prefill replica.

        When `pipelined=True`, layers stream asynchronously during prefill so only the final tail
        (`max(0, raw_ms - 0.85 * prefill_ms) + latency_ms`) is exposed on the critical path.
        """
        if nbytes <= 0.0:
            return 0.0
        gbs = (self.p2d_link_gbs_per_chip if link == "neuronlink" else self.p2d_host_gbs_per_chip) * max(1, chips_sender)
        raw_ms = self.p2d_latency_ms + nbytes / (gbs * 1e9) * 1e3
        if not pipelined:
            return raw_ms
        return self.p2d_latency_ms + max(0.0, raw_ms - 0.85 * max(0.0, prefill_ms))


@lru_cache(maxsize=None)
def load_hardware(name: str = "trn2_48xl") -> Hardware:
    d = json.loads((FABRICS / f"{name}_hw.json").read_text())
    return Hardware(**d)
