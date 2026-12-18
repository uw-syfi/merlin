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
    varlen_seqs: int = 0  # number of ragged/varlen requests packed into this prefill step
    pack_efficiency: float = 1.0  # packed real tokens / compiled prefill token budget
    pool_role: str = "unified"  # "unified" | "prefill" | "decode"
    p2d_transfer_bytes: int = 0  # KV + recurrent state bytes emitted P->D this step
    sparse_kv_fetch_bytes: int = 0  # on-demand sparse KV bytes fetched D->P this step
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

# Extended hybrid-architecture, speculative-decoding, and fabric kinds shared across Merlin stacks
# (Qwen3.8-Flash-Next, GLM-5.3-Flash, Ergo) and future ServingStudioSim hybrid importers.
HYBRID_KERNEL_KINDS: frozenset[str] = frozenset({
    "gdn_prefill",
    "gdn_decode",
    "kda_prefill",
    "kda_decode",
    "qsa_front",
    "qsa_back",
    "dsa_front",
    "dsa_back",
    "hc_mix",
    "ple_lookup",
    "mtp_draft",
    "fp8_act_quant",
    "all_to_all",
    "on_chip_ar",
    "p2d_dma",
})

ALL_SIM_KINDS: frozenset[str] = SERVINGSTUDIO_KINDS | HYBRID_KERNEL_KINDS


class KernelTable:
    """Indexed lookup of measured/simulated L1 `KernelRow`s with skew preference and exact/nearest matching.

    Allows any `StepCostModel` to override analytical/roofline component costs with real silicon or
    BIRSim L1 kernel rows exported by `kernel_bench.py --export`.
    """

    def __init__(self, rows: list[KernelRow] | None = None, *, prefer_skew: str = "real") -> None:
        self.prefer_skew = prefer_skew
        self._by_kind: dict[str, list[KernelRow]] = {}
        if rows:
            for r in rows:
                self.add(r)

    def add(self, row: KernelRow) -> None:
        if row.error or row.device_ms <= 0:
            return
        bucket = self._by_kind.setdefault(row.kind, [])
        key = json.dumps(row.args, sort_keys=True)
        for idx, prev in enumerate(bucket):
            if json.dumps(prev.args, sort_keys=True) == key:
                if prev.skew == self.prefer_skew and row.skew != self.prefer_skew:
                    return
                bucket[idx] = row
                return
        bucket.append(row)

    @classmethod
    def from_jsonl(cls, path: Path | str, *, prefer_skew: str = "real") -> "KernelTable":
        return cls(read_jsonl(path), prefer_skew=prefer_skew)

    def __len__(self) -> int:
        return sum(len(v) for v in self._by_kind.values())

    def kinds(self) -> frozenset[str]:
        return frozenset(self._by_kind.keys())

    def lookup(self, kind: str, **match_args: Any) -> KernelRow | None:
        """Return a row of `kind` matching all non-None `match_args`, preferring `prefer_skew`."""
        candidates = self._by_kind.get(kind)
        if not candidates:
            return None
        matches: list[KernelRow] = []
        for row in candidates:
            ok = True
            for k, v in match_args.items():
                if v is None:
                    continue
                if row.args.get(k) != v:
                    ok = False
                    break
            if ok:
                matches.append(row)
        if not matches:
            return None
        for row in matches:
            if row.skew == self.prefer_skew:
                return row
        return matches[-1]

    def lookup_nearest(
        self,
        kind: str,
        numeric_key: str,
        target: float,
        *,
        max_rel_diff: float = 0.25,
        **exact_args: Any,
    ) -> KernelRow | None:
        """Match `exact_args` and return the row whose `numeric_key` is closest to `target`."""
        candidates = self._by_kind.get(kind)
        if not candidates:
            return None
        best: tuple[float, int, KernelRow] | None = None
        for row in candidates:
            if any(v is not None and row.args.get(k) != v for k, v in exact_args.items()):
                continue
            val = row.args.get(numeric_key)
            if val is None:
                continue
            fval = float(val)
            rel = abs(fval - target) / max(1.0, abs(target))
            if rel > max_rel_diff:
                continue
            skew_rank = 0 if row.skew == self.prefer_skew else 1
            cand = (rel, skew_rank, row)
            if best is None or cand[:2] < best[:2]:
                best = cand
        return best[2] if best is not None else None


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
