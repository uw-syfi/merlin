"""Trainium2 performance simulator for DeepSeek-V4.1-Flash (`merlin.sim` compatible)."""

from .cost_model import DeepSeekV41CostConfig, DeepSeekV41CostModel
from .scheduler import (
    DeploymentMode,
    DSV41ReplayResult,
    TraceEvent,
    build_synthetic_trace,
    run_replay,
)

__all__ = [
    "DeepSeekV41CostConfig",
    "DeepSeekV41CostModel",
    "DeploymentMode",
    "DSV41ReplayResult",
    "TraceEvent",
    "build_synthetic_trace",
    "run_replay",
]
