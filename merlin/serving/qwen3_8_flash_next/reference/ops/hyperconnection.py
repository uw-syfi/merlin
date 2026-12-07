"""Gated hyper-connections (4 residual streams).

The residual state is ``[T, HC*H]`` (HC outer, H inner). Each HC module has a
``mix`` (block input from the streams) and a ``combine`` (inject the block
output back). The fork delays every combine to the next module's mix
(nvidia/hyperconnection.py:153-188); mathematically

    combine_and_mix(x, out, inj) == mix(combine(x, out, inj))

and the reference keeps the two halves separate so each can be compared.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .norms import grouped_gemma_rms_norm


def hc_mix(
    streams: torch.Tensor,
    norm_w: torch.Tensor,
    down_w: torch.Tensor,
    up_w: torch.Tensor,
    inject_w: torch.Tensor | None,
    eps: float,
    hc: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """streams [T, HC*H] -> (block_input [T, H], injection_logits [T, HC] | None).

    Fork: common/hyperconnection.py:203-222 and nvidia/hyperconnection.py:128-151:
      xn   = per-stream GemmaRMSNorm(streams)            (ops/hc.py:44-47)
      lora = silu((xn @ down^T) / HC)                     (ops/hc.py:100-101)
      gate = lora @ up^T
      out  = mean_s(sigmoid(gate_s) * xn_s)               (ops/hc.py:152-156)
      inj  = xn @ block_inject^T  (logits; consumed by hc_combine)
    The final mixer has no block_inject weight (use_combine=False).
    """
    xn = grouped_gemma_rms_norm(streams, norm_w, eps, hc)
    lora = F.silu(F.linear(xn, down_w) / hc)
    gate = F.linear(lora, up_w)
    T = streams.shape[0]
    mixed = (torch.sigmoid(gate.float()) * xn.float()).view(T, hc, -1).mean(dim=1)
    inj = F.linear(xn, inject_w) if inject_w is not None else None
    return mixed.to(streams.dtype), inj


def hc_combine(
    streams: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc: int,
) -> torch.Tensor:
    """streams + block_output * 2*sigmoid(inj / HC), per stream.

    Fork: common/hyperconnection.py:224-242 and nvidia/ops/hc.py:223-228; a
    missing injection applies the block output with unit weight to every
    stream (ops/hc.py:225-228; used by the MTP prelude, nvidia/mtp.py).
    """
    T = streams.shape[0]
    res = streams.float().view(T, hc, -1)
    blk = block_output.float()[:, None, :]
    if injection_logits is not None:
        blk = blk * (2.0 * torch.sigmoid(injection_logits.float() / hc))[:, :, None]
    return (res + blk).view(T, -1).to(streams.dtype)
