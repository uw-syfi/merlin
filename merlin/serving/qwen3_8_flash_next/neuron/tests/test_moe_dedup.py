"""CPU, weightless: decode MoE on unique rows (engine/program.py `DEDUP_ROWS`, `world_block(dedup=True)`).

A 32-rank world (attention DP4 x TP8, the layout of profiles B and X) is simulated in one process: the "dup" world
gather of a decode batch of N = 4 rows per group, each rank's MoE partial over its own experts (random weights,
torch router / routed / shared impls), and the world reduce-scatter. Running the MoE on each group's unique rows and
expanding the partial back gives every rank bitwise the same result as running it on all gathered copies: the
transform is exact; on device only `routed_auto`'s per-shape kernel choice differs (moe.md).
"""

from __future__ import annotations

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as P
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M

WORLD, TP, H, I, IS = 32, 8, 64, 32, 64
E_L = M.N_EXPERTS // WORLD


def _rank_weights(rank, g):
    def r(*s):
        return (torch.randn(*s, generator=g) * 0.1).to(torch.bfloat16)
    return {"gate": (torch.randn(M.N_EXPERTS, H, generator=g)).to(torch.bfloat16), "w_gu": r(E_L, H, 2, I),
            "w_down": r(E_L, I, H), "expert_start": rank * E_L, "sh_gate": r(H, IS // WORLD),
            "sh_up": r(H, IS // WORLD), "sh_down": r(IS // WORLD, H), "sh_gate_w": r(1, H)}


def _world_step(xs, weights, lay, routed, dedup):
    """xs: per group [N, H] (a group's TP ranks hold identical rows) -> per rank its rows of the summed output."""
    n = xs[0].shape[0]
    rows = torch.cat([xs[r // lay.tp] for r in range(lay.world)])         # world_gather_rows, "dup"
    parts = []
    for r in range(lay.world):
        def compute(u, r=r):
            return M.moe_block(u, weights[r], "torch_topk_first", routed, "torch")
        if dedup:
            assert P.dedup_rows(lay, n)
            parts.append(P.expand_rows(compute(P.unique_rows(rows, n, lay)), n, lay))
        else:
            parts.append(compute(rows))
    tot = parts[0].float()
    for p in parts[1:]:
        tot = tot + p.float()                                              # the reduce-scatter's sum
    return tot.chunk(lay.world, 0)


@pytest.mark.parametrize("routed", ["torch_gather_w", "torch_dense", "torch_gather"])
def test_unique_rows_world_is_bitwise(routed):
    g = torch.Generator().manual_seed(0)
    lay = P.Layout(WORLD, TP, True)
    weights = [_rank_weights(r, g) for r in range(WORLD)]
    xs = [torch.randn(4, H, generator=g).to(torch.bfloat16) for _ in range(lay.dp)]
    a = _world_step(xs, weights, lay, routed, dedup=False)
    b = _world_step(xs, weights, lay, routed, dedup=True)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_dedup_scope():
    split8, split4, rep = P.Layout(32, 8, True), P.Layout(32, 4, True), P.Layout(32, 8, False)
    assert P.dedup_rows(split8, 4)                                          # decode B = 4 at TP 8 (profiles B, X)
    assert not P.dedup_rows(split8, 8) and not P.dedup_rows(split8, 1)     # sliced / not measured
    assert not P.dedup_rows(split4, 4)                                      # profile A: B = 4 x 2 rows is sliced
    assert not P.dedup_rows(rep, 4)
