"""DeepSeek-V4.1-Flash Trainium2 architecture config and performance simulator.

Pure-Python (zero PyTorch / Neuron SDK dependency), compatible with `merlin.sim`.
"""

from .config import DeepSeekV41Config, MemoryBudget, Trn2Spec

__all__ = [
    "DeepSeekV41Config",
    "MemoryBudget",
    "Trn2Spec",
]
