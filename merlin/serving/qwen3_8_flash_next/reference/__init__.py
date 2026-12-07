"""Pure-PyTorch CPU reference (correctness oracle) for Qwen3.8-Flash-Next."""

from .config import DEFAULT_MODEL_DIR, TextConfig
from .model import FlashNextReference, ModelState

__all__ = ["DEFAULT_MODEL_DIR", "FlashNextReference", "ModelState", "TextConfig"]
