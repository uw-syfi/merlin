"""Token embedding and LM head (untied; no final norm -- the final HC mixer
produces the sampled stream, nvidia/model.py:577-590)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def embed(input_ids: torch.Tensor, table: torch.Tensor, hc: int) -> torch.Tensor:
    """Token embedding replicated to every HC stream: [T, HC*H] (nvidia/model.py:505-506)."""
    return F.embedding(input_ids.long(), table).repeat(1, hc)


def lm_head(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.linear(x, w).float()
