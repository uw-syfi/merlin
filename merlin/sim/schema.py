"""Pure-Python simulator schemas shared across Merlin stacks and ServingStudioSim.

`KernelRow` emits the exact JSONL contract expected by ServingStudioSim's Neuron bench
importer (`tools/neuron-bench-import/ergo_rows.py --bench <file>.jsonl`):

    {"kind": "moe_partial", "args": {...}, "device_ms": 1.09, ...}

so any 1-chip (`trn2.3xlarge`) contributor can export single-core measurements from a
Merlin model stack and project full-node (`trn2.48xlarge`) impact directly in
ServingStudioSim or in Merlin's virtual-clock scheduler replay.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class KernelRow:
    """Single-rank L1 kernel or collective measurement compatible with ServingStudioSim."""

    kind: str  # e.g. "moe_partial", "gqa_decode", "gqa_prefill", "gqa_proj", "all_gather", "reduce_scatter"
    args: dict[str, Any]  # per-rank shape/config dict matching ServingStudio L1_CONTRACT
    device_ms: float  # > 0.0 for valid silicon timing; 0.0 allowed for sim/ref parity-only rows
    impl: str = "est"  # backend impl tag (maps to `neuron_<impl>` in ServingStudio)
    backend: str = "device"  # "device" | "birsim" | "sim" | "ref" | "imported"
    provenance: str = ""  # e.g. "j540", "trn2.3xlarge:1core", "fit:j359"
    skew: str = "uniform"  # "uniform" | "real" | custom routing-skew preset name
    parity_max_abs: float | None = None
    parity_rel_l2: float | None = None
    error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.kind or not isinstance(self.kind, str):
            raise ValueError("KernelRow.kind must be a non-empty string")
        if not isinstance(self.args, dict) or not self.args:
            raise ValueError("KernelRow.args must be a non-empty dict")
        if self.device_ms < 0:
            raise ValueError(f"KernelRow.device_ms must be >= 0, got {self.device_ms}")
        if self.backend == "device" and not self.error and self.device_ms <= 0:
            raise ValueError("Valid device KernelRow must have device_ms > 0")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Keep exported JSONL compact while preserving required ServingStudio keys.
        return {k: v for k, v in d.items() if v is not None and v != {} and v != ""}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "KernelRow":
        known = set(cls.__dataclass_fields__)
        extra = {k: v for k, v in raw.items() if k not in known}
        base = {k: v for k, v in raw.items() if k in known}
        if extra:
            merged_meta = dict(base.get("meta") or {})
            merged_meta.update(extra)
            base["meta"] = merged_meta
        row = cls(**base)
        row.validate()
        return row


@dataclass(frozen=True)
class StepSummary:
    """Model-agnostic summary of a single serving engine step for virtual-clock pricing."""

    step_kind: str  # "prefill" | "decode" | "verify" | "mixed"
    groups_total: int = 1
    groups_busy: int = 1
    is_sp: bool = False
    prefill_tokens: int = 0
    prefill_chunk: int = 0
    decode_rows: int = 0  # total real decode/verify rows across all groups
    decode_seqs: int = 0  # distinct active decoding sequences across all groups
    verify_blocks: int = 0  # sequences running speculative verification this step
    draft_tokens: int = 0  # n drafts per verifying sequence (block width S = n + 1)
    max_context: int = 0
    mean_context: int = 0
    host_kv_fills: int = 0  # global KV pages reloaded from host DRAM this step
    host_kv_spills: int = 0  # global KV pages spilled to host DRAM this step
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StepCost:
    """Predicted wall-clock breakdown of one engine step (milliseconds)."""

    device_ms: float
    host_ms: float = 0.0
    kv_transfer_ms: float = 0.0
    breakdown: dict[str, float] = field(default_factory=dict)

    @property
    def total_ms(self) -> float:
        return self.device_ms + self.host_ms + self.kv_transfer_ms


@runtime_checkable
class StepCostModel(Protocol):
    """Protocol implemented by model-specific or ServingStudio-backed step cost models."""

    @property
    def name(self) -> str: ...

    def price_step(self, step: StepSummary) -> StepCost: ...


@dataclass(frozen=True)
class AlignmentMetric:
    """Single simulator-vs-hardware comparison metric."""

    name: str
    unit: str
    measured: float
    sim_predicted: float
    max_error_pct: float = 15.0

    @property
    def error_pct(self) -> float:
        if self.measured == 0:
            return 0.0 if self.sim_predicted == 0 else float("inf")
        return 100.0 * (self.sim_predicted - self.measured) / self.measured

    @property
    def within_tolerance(self) -> bool:
        return abs(self.error_pct) <= self.max_error_pct


@dataclass
class AlignmentReport:
    """Simulator calibration checkpoint comparing predicted vs real silicon metrics."""

    model: str
    profile: str
    hardware: str
    run_id: str
    date: str
    commit: str
    metrics: list[AlignmentMetric] = field(default_factory=list)
    notes: str = ""

    @property
    def all_within_tolerance(self) -> bool:
        return all(m.within_tolerance for m in self.metrics)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "profile": self.profile,
            "hardware": self.hardware,
            "run_id": self.run_id,
            "date": self.date,
            "commit": self.commit,
            "notes": self.notes,
            "all_within_tolerance": self.all_within_tolerance,
            "metrics": [
                {
                    **asdict(m),
                    "error_pct": round(m.error_pct, 2),
                    "within_tolerance": m.within_tolerance,
                }
                for m in self.metrics
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AlignmentReport":
        metrics = [
            AlignmentMetric(
                name=m["name"],
                unit=m["unit"],
                measured=float(m["measured"]),
                sim_predicted=float(m["sim_predicted"]),
                max_error_pct=float(m.get("max_error_pct", 15.0)),
            )
            for m in data.get("metrics", [])
        ]
        return cls(
            model=data["model"],
            profile=data["profile"],
            hardware=data["hardware"],
            run_id=data["run_id"],
            date=data["date"],
            commit=data["commit"],
            notes=data.get("notes", ""),
            metrics=metrics,
        )


def write_jsonl(path: Path | str, rows: list[KernelRow]) -> int:
    """Write validated `KernelRow` items as JSONL (one JSON object per line)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            row.validate()
            fh.write(json.dumps(row.to_dict(), sort_keys=True) + "\n")
    return len(rows)


def read_jsonl(path: Path | str) -> list[KernelRow]:
    """Read and validate `KernelRow` entries from a JSONL file."""
    src = Path(path)
    rows: list[KernelRow] = []
    with src.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            try:
                raw = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{src}:{lineno}: invalid JSON: {exc}") from exc
            rows.append(KernelRow.from_dict(raw))
    return rows


# Compute kinds supported by ServingStudioSim's `tools/neuron-bench-import/ergo_rows.py --bench`.
SERVINGSTUDIO_KINDS: frozenset[str] = frozenset({
    "gqa_proj",
    "gqa_decode",
    "gqa_prefill",
    "moe_partial",
    "dense_ffn_partial",
    "lm_head",
    "embed",
})


def filter_servingstudio_rows(
    rows: list[KernelRow],
    *,
    prefer_skew: str = "real",
    allowed_kinds: frozenset[str] = SERVINGSTUDIO_KINDS,
) -> list[KernelRow]:
    """Filter & deduplicate `KernelRow`s so `ServingStudioSim`'s bench importer accepts them cleanly.

    ServingStudio's `ergo_rows.py --bench` indexes rows by `(kind, args)` and raises `KeyError` on
    non-compute kinds (e.g., `draft_ring`, `moe_router`). When both `skew="real"` and `skew="uniform"`
    measurements exist for the same `(kind, args)` cell, keep `prefer_skew` so a later uniform row
    cannot silently overwrite a real-skew measurement.
    """
    chosen: dict[tuple[str, str], KernelRow] = {}
    order: list[tuple[str, str]] = []
    for r in rows:
        if r.error or r.device_ms <= 0 or r.kind not in allowed_kinds:
            continue
        key = (r.kind, json.dumps(r.args, sort_keys=True))
        if key not in chosen:
            chosen[key] = r
            order.append(key)
        else:
            prev = chosen[key]
            # Prefer `prefer_skew` over other skew presets; otherwise later row wins.
            if prev.skew == prefer_skew and r.skew != prefer_skew:
                continue
            chosen[key] = r
    return [chosen[k] for k in order]
