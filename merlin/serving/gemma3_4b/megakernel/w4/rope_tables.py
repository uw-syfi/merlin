"""Gemma-3 rotary tables for the fixed decode position, computed on the host like the reference."""
import torch


def rope_table(head_dim: int, position: int) -> torch.Tensor:
    """[1024] fp32: local (theta 1e4) cos|sin, then global (theta 1e6, factor 8) cos|sin."""
    parts = []
    for theta, factor in ((10_000.0, 1.0), (1_000_000.0, 8.0)):
        inv = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
        phase = torch.tensor([float(position)], dtype=torch.float64)[:, None] / factor * inv[None]
        phase = torch.cat((phase, phase), dim=-1)[0]
        parts += [phase.cos().float(), phase.sin().float()]
    return torch.cat(parts)
