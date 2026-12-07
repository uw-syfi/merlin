"""Hyper-connection regions for the Sim L1 profiler (inputs as in bench/bench_hc.py).

Kinds (Sim table names): grouped_rms_norm (the HC entry norm), hc_mix, hc_mix_final, hc_combine, hc_combine_mix.
Args: num_tokens, hidden_size, hc_mult (or num_groups), lowrank, dtype. HC weights are replicated per rank, so
the per-rank cost is the op at the rank's token count.
"""

from __future__ import annotations

import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import hyperconnection as hcn

from . import Region, builder


def _weights(D, R, hc, inject=True):
    g = torch.Generator().manual_seed(0)
    w = {
        "norm": torch.randn(D, generator=g) * 0.1,
        "down": torch.randn(R, D, generator=g) * 0.01,
        "up": torch.randn(D, R, generator=g) * 0.05,
        "inject": torch.randn(hc, D, generator=g) * 0.01 if inject else None,
    }
    return hcn.to_device(hcn.shard_hc_weights(w), rt.device(0))


def _streams(T, D, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(T, D, generator=g).to(torch.bfloat16).to(rt.device(0))


def _check(hidden_size, hc):
    if hc != hcn.HC or hidden_size != hcn.HIDDEN:
        raise ValueError(f"hyper-connection ops are built for hc={hcn.HC}, hidden={hcn.HIDDEN}")


@builder("grouped_rms_norm")
def grouped_rms_norm(impl, num_tokens, hidden_size, num_groups, hidden_dtype="bf16"):
    if impl != "torch":
        raise ValueError(impl)
    _check(hidden_size, num_groups)
    D = hidden_size * num_groups
    w = _weights(D, hcn.RANK, num_groups)
    s = _streams(num_tokens, D)
    return Region(hcn.grouped_gemma_rms_norm, (s, w["norm"]), bytes=2.0 * 2 * num_tokens * D)


def _mix_args(num_tokens, hidden_size, hc_mult, lowrank, inject):
    _check(hidden_size, hc_mult)
    if lowrank != hcn.RANK:
        raise ValueError(f"lowrank must be {hcn.RANK}")
    D = hidden_size * hc_mult
    w = _weights(D, lowrank, hc_mult, inject)
    return w, _streams(num_tokens, D)


@builder("hc_mix")
def hc_mix(impl, num_tokens, hidden_size, hc_mult, lowrank, dtype="bf16"):
    w, s = _mix_args(num_tokens, hidden_size, hc_mult, lowrank, True)
    fn = hcn.IMPLS["hc_mix"][impl]
    D = hidden_size * hc_mult
    return Region(fn, (s, w["norm"], w["down"], w["up"], w["inject"], hcn.EPS, hc_mult, w["down_inject"]),
                  flops=2.0 * num_tokens * D * (2 * lowrank + hc_mult))


@builder("hc_mix_final")
def hc_mix_final(impl, num_tokens, hidden_size, hc_mult, lowrank, dtype="bf16"):
    if impl != "torch":
        raise ValueError(impl)
    w, s = _mix_args(num_tokens, hidden_size, hc_mult, lowrank, False)
    D = hidden_size * hc_mult
    return Region(hcn.hc_mix_torch, (s, w["norm"], w["down"], w["up"], None, hcn.EPS, hc_mult, None),
                  flops=2.0 * num_tokens * D * 2 * lowrank)


@builder("hc_combine")
def hc_combine(impl, num_tokens, hidden_size, hc_mult, hidden_dtype="bf16"):
    if impl != "torch":
        raise ValueError(impl)
    _check(hidden_size, hc_mult)
    D = hidden_size * hc_mult
    g = torch.Generator().manual_seed(2)
    y = torch.randn(num_tokens, hidden_size, generator=g).to(torch.bfloat16).to(rt.device(0))
    inj = torch.randn(num_tokens, hc_mult, generator=g).to(torch.bfloat16).to(rt.device(0))
    return Region(hcn.hc_combine_torch, (_streams(num_tokens, D), y, inj), bytes=2.0 * num_tokens * (2 * D + hidden_size))


@builder("hc_combine_mix")
def hc_combine_mix(impl, num_tokens, hidden_size, hc_mult, lowrank, dtype="bf16"):
    w, s = _mix_args(num_tokens, hidden_size, hc_mult, lowrank, True)
    g = torch.Generator().manual_seed(2)
    y = torch.randn(num_tokens, hidden_size, generator=g).to(torch.bfloat16).to(rt.device(0))
    inj = torch.randn(num_tokens, hc_mult, generator=g).to(torch.bfloat16).to(rt.device(0))
    fn = hcn.IMPLS["hc_combine_mix"][impl]
    D = hidden_size * hc_mult
    return Region(fn, (s, y, inj, w["norm"], w["down"], w["up"], w["inject"], hcn.EPS, hc_mult, w["down_inject"]),
                  flops=2.0 * num_tokens * D * (2 * lowrank + hc_mult))
