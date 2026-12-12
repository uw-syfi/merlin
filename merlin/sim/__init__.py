"""Shared pure-Python simulator contracts and ServingStudio bridge for Merlin.

`merlin.sim` is a thin, dependency-free shared package (importable without PyTorch or
the AWS Neuron SDK, enforced by `scripts/check_boundaries.py`). Model-specific cost
models, kernel microbenches, routing-skew fixtures, and calibrated profiles live inside
each vertical stack under `merlin/serving/<model>/sim/`.
"""

from .disagg import DisaggClusterRunner, LinkSpec, PoolSpec
from .explore import DesignPoint, format_pareto_table, pareto_frontier, reference_gpu_targets, write_explore_report
from .hardware import Hardware, load_hardware
from .roofline import EngineOp, OpRoofline, max_experts_expected, price_op, trips_expected
from .runner import ReplaySummary, SimTimingAdapter, VirtualClock, build_servingstudio_import_cmd
from .schema import (
    ALL_SIM_KINDS,
    HYBRID_KERNEL_KINDS,
    SERVINGSTUDIO_KINDS,
    AlignmentMetric,
    AlignmentReport,
    KernelRow,
    KernelTable,
    StepCost,
    StepCostModel,
    StepSummary,
    filter_servingstudio_rows,
    read_jsonl,
    write_jsonl,
)

__all__ = [
    "ALL_SIM_KINDS",
    "AlignmentMetric",
    "AlignmentReport",
    "DesignPoint",
    "DisaggClusterRunner",
    "EngineOp",
    "HYBRID_KERNEL_KINDS",
    "Hardware",
    "KernelRow",
    "KernelTable",
    "LinkSpec",
    "OpRoofline",
    "PoolSpec",
    "ReplaySummary",
    "SERVINGSTUDIO_KINDS",
    "SimTimingAdapter",
    "StepCost",
    "StepCostModel",
    "StepSummary",
    "VirtualClock",
    "build_servingstudio_import_cmd",
    "filter_servingstudio_rows",
    "format_pareto_table",
    "load_hardware",
    "max_experts_expected",
    "pareto_frontier",
    "price_op",
    "read_jsonl",
    "reference_gpu_targets",
    "trips_expected",
    "write_explore_report",
    "write_jsonl",
]
