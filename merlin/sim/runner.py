"""Virtual-clock replay utilities and ServingStudioSim CLI bridge.

Used by model-specific `SimRunner` adapters (e.g., `merlin.serving.ergo.sim.sim_runner`)
to drive a stack's *real* Python scheduler & KV cache against calibrated Trainium2 step
costs on CPU without duplicating scheduler logic in a separate simulator repo.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .schema import StepCost, StepCostModel, StepSummary


class VirtualClock:
    """Deterministic monotonic simulation clock (seconds)."""

    def __init__(self, start_s: float = 0.0) -> None:
        self._now_s = float(start_s)

    @property
    def now_s(self) -> float:
        return self._now_s

    @property
    def now_ms(self) -> float:
        return self._now_s * 1e3

    def advance_ms(self, delta_ms: float) -> float:
        if delta_ms < 0:
            raise ValueError(f"VirtualClock cannot move backward: {delta_ms}")
        self._now_s += delta_ms / 1e3
        return self._now_s

    def advance_to(self, target_s: float) -> float:
        if target_s > self._now_s:
            self._now_s = float(target_s)
        return self._now_s


@dataclass
class ReplaySummary:
    """Aggregated serving metrics from a virtual-clock replay."""

    model_name: str
    chips: int
    wall_s: float
    total_steps: int
    prefill_steps: int
    decode_steps: int
    verify_steps: int
    prefill_device_s: float
    decode_device_s: float
    host_gap_s: float
    kv_transfer_s: float
    prompt_tokens: int
    cached_tokens: int
    prefill_tokens: int
    output_tokens: int
    completed_requests: int
    ttft_ms_p50: float
    ttft_ms_p90: float
    itl_ms_p50: float
    itl_ms_p90: float
    sp_prefill_steps: int = 0
    lone_prefill_steps: int = 0
    host_kv_fills: int = 0
    host_kv_spills: int = 0
    breakdown_s: dict[str, float] = field(default_factory=dict)

    @property
    def tok_per_s_per_chip(self) -> float:
        if self.wall_s <= 0 or self.chips <= 0:
            return 0.0
        # AgentX-style total throughput (prompt + cached + output) / wall / chips.
        return (self.prompt_tokens + self.output_tokens) / self.wall_s / self.chips

    @property
    def output_tok_per_s_per_chip(self) -> float:
        if self.wall_s <= 0 or self.chips <= 0:
            return 0.0
        return self.output_tokens / self.wall_s / self.chips

    @property
    def cache_read_pct(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        return 100.0 * self.cached_tokens / self.prompt_tokens

    @property
    def prefill_tok_per_s_busy(self) -> float:
        if self.prefill_device_s <= 0:
            return 0.0
        return self.prefill_tokens / self.prefill_device_s

    @property
    def mean_decode_step_ms(self) -> float:
        n = self.decode_steps + self.verify_steps
        if n <= 0:
            return 0.0
        return 1e3 * self.decode_device_s / n

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "chips": self.chips,
            "wall_s": round(self.wall_s, 3),
            "tok_per_s_per_chip": round(self.tok_per_s_per_chip, 2),
            "output_tok_per_s_per_chip": round(self.output_tok_per_s_per_chip, 2),
            "cache_read_pct": round(self.cache_read_pct, 2),
            "prefill_tok_per_s_busy": round(self.prefill_tok_per_s_busy, 1),
            "mean_decode_step_ms": round(self.mean_decode_step_ms, 2),
            "total_steps": self.total_steps,
            "prefill_steps": self.prefill_steps,
            "decode_steps": self.decode_steps,
            "verify_steps": self.verify_steps,
            "prefill_device_s": round(self.prefill_device_s, 3),
            "decode_device_s": round(self.decode_device_s, 3),
            "host_gap_s": round(self.host_gap_s, 3),
            "kv_transfer_s": round(self.kv_transfer_s, 3),
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "prefill_tokens": self.prefill_tokens,
            "output_tokens": self.output_tokens,
            "completed_requests": self.completed_requests,
            "ttft_ms_p50": round(self.ttft_ms_p50, 1),
            "ttft_ms_p90": round(self.ttft_ms_p90, 1),
            "itl_ms_p50": round(self.itl_ms_p50, 1),
            "itl_ms_p90": round(self.itl_ms_p90, 1),
            "sp_prefill_steps": self.sp_prefill_steps,
            "lone_prefill_steps": self.lone_prefill_steps,
            "host_kv_fills": self.host_kv_fills,
            "host_kv_spills": self.host_kv_spills,
            "breakdown_s": {k: round(v, 3) for k, v in sorted(self.breakdown_s.items())},
        }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    frac = k - lo
    return xs[lo] + frac * (xs[hi] - xs[lo])


class SimTimingAdapter:
    """Tracks step costs and request TTFT/ITL metrics on a `VirtualClock`."""

    def __init__(self, cost_model: StepCostModel, chips: int = 16, clock: VirtualClock | None = None) -> None:
        self.cost_model = cost_model
        self.chips = chips
        self.clock = clock or VirtualClock()
        self.steps: list[tuple[StepSummary, StepCost]] = []
        self.breakdown_s: dict[str, float] = {}
        self.prefill_steps = 0
        self.sp_prefill_steps = 0
        self.lone_prefill_steps = 0
        self.decode_steps = 0
        self.verify_steps = 0
        self.host_kv_fills = 0
        self.host_kv_spills = 0
        self.prefill_device_s = 0.0
        self.decode_device_s = 0.0
        self.host_gap_s = 0.0
        self.kv_transfer_s = 0.0
        self.prefill_tokens = 0
        self._arrived_s: dict[int, float] = {}
        self._last_tok_s: dict[int, float] = {}
        self._ttfts_ms: list[float] = []
        self._itls_ms: list[float] = []
        self._prompt_tokens = 0
        self._cached_tokens = 0
        self._output_tokens = 0
        self._completed = 0

    def note_arrival(self, rid: int, prompt_tokens: int) -> None:
        self._arrived_s[rid] = self.clock.now_s
        self._prompt_tokens += prompt_tokens

    def record_step(self, summary: StepSummary) -> StepCost:
        cost = self.cost_model.price_step(summary)
        self.clock.advance_ms(cost.total_ms)
        self.steps.append((summary, cost))
        if summary.step_kind == "prefill":
            self.prefill_steps += 1
            if summary.is_sp:
                self.sp_prefill_steps += 1
            else:
                self.lone_prefill_steps += 1
            self.prefill_device_s += cost.device_ms / 1e3
            self.prefill_tokens += summary.prefill_tokens
        elif summary.step_kind == "verify":
            self.verify_steps += 1
            self.decode_device_s += cost.device_ms / 1e3
        else:
            self.decode_steps += 1
            self.decode_device_s += cost.device_ms / 1e3
        self.host_kv_fills += summary.host_kv_fills
        self.host_kv_spills += summary.host_kv_spills
        self.host_gap_s += cost.host_ms / 1e3
        self.kv_transfer_s += cost.kv_transfer_ms / 1e3
        for k, v in cost.breakdown.items():
            self.breakdown_s[k] = self.breakdown_s.get(k, 0.0) + v / 1e3
        return cost

    def note_tokens(self, rid: int, count: int, cached_tokens: int = 0, finished: bool = False) -> None:
        now = self.clock.now_s
        if count > 0:
            self._output_tokens += count
            if rid not in self._last_tok_s:
                t0 = self._arrived_s.get(rid, now)
                self._ttfts_ms.append((now - t0) * 1e3)
                self._cached_tokens += cached_tokens
                if count > 1:
                    # Accepted speculative burst tokens share this verify step's latency.
                    step_ms = self.steps[-1][1].total_ms if self.steps else 0.0
                    per_tok = step_ms / count
                    self._itls_ms.extend([per_tok] * (count - 1))
            else:
                dt_ms = (now - self._last_tok_s[rid]) * 1e3
                per_tok = dt_ms / count
                self._itls_ms.extend([per_tok] * count)
            self._last_tok_s[rid] = now
        if finished:
            self._completed += 1

    def summary(self) -> ReplaySummary:
        return ReplaySummary(
            model_name=self.cost_model.name,
            chips=self.chips,
            wall_s=self.clock.now_s,
            total_steps=len(self.steps),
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
            sp_prefill_steps=self.sp_prefill_steps,
            lone_prefill_steps=self.lone_prefill_steps,
            host_kv_fills=self.host_kv_fills,
            host_kv_spills=self.host_kv_spills,
            breakdown_s=dict(self.breakdown_s),
        )


def build_servingstudio_import_cmd(
    sim_repo: Path | str,
    bench_files: list[Path | str],
    db_path: Path | str,
    model: str = "ergo",
    report_path: Path | str | None = None,
    dry_run: bool = False,
) -> list[str]:
    """Construct the exact ServingStudioSim L1 bench-import command for a model."""
    root = Path(sim_repo)
    importer_scripts = {
        "ergo": root / "tools" / "neuron-bench-import" / "ergo_rows.py",
        "glm5": root / "tools" / "neuron-bench-import" / "glm5_rows.py",
        "qwen": root / "tools" / "neuron-bench-import" / "qwen_rows.py",
    }
    if model not in importer_scripts:
        raise ValueError(f"Unsupported ServingStudioSim importer model: {model!r}")
    script = importer_scripts[model]
    cmd = ["uv", "run", "--no-sync", "python", str(script)]
    for bf in bench_files:
        cmd.extend(["--bench", str(bf)])
    cmd.extend(["--db", str(db_path)])
    if report_path is not None:
        cmd.extend(["--report", str(report_path)])
    if dry_run:
        cmd.append("--dry-run")
    return cmd
