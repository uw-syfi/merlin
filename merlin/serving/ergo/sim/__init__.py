"""Simulator-native Ergo plugin (`merlin/serving/ergo/sim`).

Provides:
- `ErgoCostConfig` / `ErgoCostModel`: calibrated Trainium2 step cost model (`j516`, `j537`,
  `j538`, `j540`, `j565`) supporting 1-chip L1 `KernelRow` overrides (`with_bench_rows`).
- `ErgoSimRunner`: single-source-of-truth virtual-clock `ModelRunner` that drives Ergo's
  *real* Python `Scheduler`, `BatchSpecScheduler`, and `KVGroup` on CPU.
- `birsim_run` / `has_birsim`: CPU `neuronx-cc` NEFF compile + BIRSim helper.
- `kernel_bench.py`: 1-core kernel parity & L1 JSONL exporter (`ref|sim|birsim|device`).
- `replay.py`: turnkey CPU trace replay & A/B comparison CLI.
"""

from .birsim import birsim_run, has_birsim
from .cost_model import ErgoCostConfig, ErgoCostModel
from .sim_runner import ErgoSimRunner, summarize_step_batch

__all__ = [
    "ErgoCostConfig",
    "ErgoCostModel",
    "ErgoSimRunner",
    "birsim_run",
    "has_birsim",
    "summarize_step_batch",
]
