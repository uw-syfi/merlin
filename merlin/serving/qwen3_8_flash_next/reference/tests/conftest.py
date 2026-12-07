import pytest
import torch

from pathlib import Path

from merlin.serving.qwen3_8_flash_next.reference import DEFAULT_MODEL_DIR, FlashNextReference

torch.manual_seed(0)


@pytest.fixture(scope="session")
def model4():
    """Truncated model: layers 0-3 (GDN, GDN+PLE, GDN, QSA) + final mixer + lm_head."""
    if not Path(DEFAULT_MODEL_DIR).exists():
        pytest.skip(f"Qwen3.8-Flash-Next weights not found at {DEFAULT_MODEL_DIR}")
    return FlashNextReference(layers=[0, 1, 2, 3])


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))
