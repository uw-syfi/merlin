"""Shared pure-Python simulator contracts and ServingStudio bridge for Merlin.

`merlin.sim` is a thin, dependency-free shared package (importable without PyTorch or
the AWS Neuron SDK, enforced by `scripts/check_boundaries.py`). Model-specific cost
models, kernel microbenches, routing-skew fixtures, and calibrated profiles live inside
each vertical stack under `merlin/serving/<model>/sim/`.
"""

from .runner import ReplaySummary, SimTimingAdapter, VirtualClock, build_servingstudio_import_cmd
from .schema import (
    AlignmentMetric,
    AlignmentReport,
    KernelRow,
    StepCost,
    StepCostModel,
    StepSummary,
    read_jsonl,
    write_jsonl,
)

__all__ = [
    "AlignmentMetric",
    "AlignmentReport",
    "KernelRow",
    "ReplaySummary",
    "SimTimingAdapter",
    "StepCost",
    "StepCostModel",
    "StepSummary",
    "VirtualClock",
    "build_servingstudio_import_cmd",
    "read_jsonl",
    "write_jsonl",
]
