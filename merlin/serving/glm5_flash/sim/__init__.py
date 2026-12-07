"""Simulator-native development package for GLM-5.3-Flash (`merlin/serving/glm5_flash/sim`).

Pure-Python (zero PyTorch / Neuron SDK imports required for cost modeling and scheduler
replay) so laptop/CI contributors can iterate on scheduler, prefix-cache, host-tier,
prefill-coalescing, MTP speculative decoding, and kernel-cost what-if studies in seconds,
and 1-chip (`trn2.3xlarge`) contributors can project single-core NKI kernel measurements
onto full 16-chip (`trn2.48xlarge`, 2 replicas x 32 LNC2 cores) workloads.
"""

from .cost_model import Glm5CostConfig, Glm5CostModel
from .sim_runner import Glm5SimRunner, host_unit_bytes, summarize_plan

__all__ = [
    "Glm5CostConfig",
    "Glm5CostModel",
    "Glm5SimRunner",
    "host_unit_bytes",
    "summarize_plan",
]
