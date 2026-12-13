"""Plan 49 (5fa92dc) on the PD prefill window path: a window's pad tail past its chunk must stay out of the routed
experts' schedule, so the real rows' MoE output does not depend on what the padded rows hold.

The window step's MoE runs on the world-gathered rows, (group, window)-major, Tw rows per window. `moe_live_windows`
(engine.window_live: each window's chunk length) gives 1.0 to a window's real rows and 0.0 to its pad tail and to
pad windows; moe_block multiplies the router's top-k weights by it, so a padded row gets no expert block. With the
FP8 gathered kernel's torch transcription (`emulate_gathered`: the same block schedule and fp32 running sums) the
real rows come out bitwise equal whatever garbage the padded rows hold (random values and routings), and the
control without the mask shows the regrouping."""

from __future__ import annotations

import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_active_fp8 import _fp8_experts
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_prefill_fp8 import emulated  # noqa: F401

EL, H, I, ES, TW = 8, 256, 128, 8, 32
COUNTS = [[32, 7, 0, 19], [32, 32, 3, 0]]  # per group, per window: real rows (0: a pad window)


def _rows(seed_pad: int, pad_local: bool):
    """Gathered x and routing: real rows identical across calls; padded rows random (seed_pad), routed onto local
    experts between the real rows' (pad_local) or nowhere local."""
    live = prog.moe_live_windows(COUNTS, TW)
    T = live.numel()
    real = live > 0
    g = torch.Generator().manual_seed(5)
    x = torch.randn(T, H, generator=g)
    tw = torch.softmax(torch.randn(T, M.TOP_K, generator=g), -1)
    tid = torch.tensor([[ES, ES + 2, ES + 4] + list(range(100, 100 + M.TOP_K - 3))] * T)
    gp = torch.Generator().manual_seed(seed_pad)
    x[~real] = torch.randn(int((~real).sum()), H, generator=gp) * 3
    tw[~real] = torch.softmax(torch.randn(int((~real).sum()), M.TOP_K, generator=gp), -1)
    if pad_local:
        tid[~real] = torch.tensor([ES + 1, ES + 3, ES + 5] + list(range(100, 100 + M.TOP_K - 3)))
    return x.bfloat16(), tw, tid, live, real


def test_window_live_counts_rows():
    live = prog.moe_live_windows(COUNTS, TW)
    assert live.view(2, 4, TW).sum(-1).tolist() == [[float(n) for n in g] for g in COUNTS]
    assert all(bool((live.view(2, 4, TW)[g, w, :n] == 1).all()) for g in range(2) for w, n in enumerate(COUNTS[g]))


def test_garbage_pad_rows_leave_real_rows_bitwise(emulated):  # noqa: F811
    w = _fp8_experts(EL, H, I, seed=1)
    outs = []
    for seed, local in ((1, True), (2, True), (3, False)):
        x, tw, tid, live, real = _rows(seed, local)
        y = M.routed_gathered_fp8(x, tw * live[:, None], tid, w, ES)
        outs.append(y[real])
        assert bool((y[~real] == 0).all())  # padded rows get no routed work at all
    assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])


def test_without_the_mask_pad_rows_regroup_real_rows(emulated):  # noqa: F811
    """Control: the same calls without the mask (the window path before plan 49's port: whole windows live) change
    the real rows' fp32 sums."""
    w = _fp8_experts(EL, H, I, seed=1)
    sums = []
    for seed, local in ((1, True), (3, False)):
        x, tw, tid, live, real = _rows(seed, local)
        sums.append(M._GATHERED_FP8[2](*M.gathered_fp8_inputs(x, tw, tid, w, ES, rows=32)).view(
            2, x.shape[0], H).sum(0)[real])
    assert not torch.equal(sums[0], sums[1])
