"""CPU, weightless: the padded slicing of a world-gathered MoE block (engine/program.py `Layout.padded`,
EngineConfig.moe_pad_rows; plan 56 job 2's B10). A 32-rank world (attention TP4 x DP8, PD_DECODE_8C's layout) is
simulated in one process: a group's n rows (n % 4 != 0: B10's 30 verify rows, its 10 MTP pass-2 rows) are padded with
zero rows to a multiple of 4 and sliced over the TP group, so the world all-gather moves dp x slice_rows(n) rows (T =
256 at B10) instead of every rank's copy (T = 960); `moe_live_rows` marks the pad rows 0.0 and the reduce-scatter +
TP all-gather return each rank its group's n rows of the summed partials.
"""

from __future__ import annotations

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as P

WORLD, TP, H = 32, 4, 16


def _gather(monkeypatch, lay, xs):
    """world_gather_rows on every rank (xs[g]: group g's rows, replicated over its TP ranks) -> the world gather."""
    parts = {}
    for r in range(lay.world):
        def ag(t, group, r=r):
            assert group == "world"
            parts[r] = t
            return t
        monkeypatch.setattr(P, "_all_gather", ag)
        P.world_gather_rows(xs[r // lay.tp], lay, torch.tensor([r % lay.tp]))
    return torch.cat([parts[r] for r in range(lay.world)])


def _scatter(monkeypatch, lay, total, n):
    """world_scatter_rows on every rank of the summed partials `total` -> per rank its rows."""
    chunks = total.chunk(lay.world, 0)
    out = []
    for r in range(lay.world):
        g = r // lay.tp
        monkeypatch.setattr(P, "_reduce_scatter", lambda t, group, r=r: chunks[r])
        monkeypatch.setattr(P, "_all_gather", lambda t, group, g=g: torch.cat(chunks[g * lay.tp:(g + 1) * lay.tp]))
        out.append(P.world_scatter_rows(total, n, lay))
    return out


@pytest.mark.parametrize("n,np_", [(30, 32), (10, 12), (2, 4)])
def test_padded_world_gather_and_scatter(monkeypatch, n, np_):
    lay = P.Layout(WORLD, TP, True, pad=True)
    assert lay.padded(n) and lay.slice_rows(n) == np_ and not P.dedup_rows(lay, n)
    g = torch.Generator().manual_seed(n)
    xs = [torch.randn(n, H, generator=g).to(torch.bfloat16) for _ in range(lay.dp)]
    rows = _gather(monkeypatch, lay, xs)
    want = torch.cat([torch.cat([x, torch.zeros(np_ - n, H, dtype=x.dtype)]) for x in xs])
    assert rows.shape == (lay.dp * np_, H) and torch.equal(rows, want)  # group-major, zero pad rows
    live = [n, n - 3, False, True, 1, n, 0, n]
    m = P.moe_live_rows(lay, live, n)
    k = [n if v is True else int(v) for v in live]
    assert m.tolist() == [1.0 if j < k[gg] else 0.0 for gg in range(lay.dp) for j in range(np_)]
    # every rank's partial of the gathered rows, summed by the reduce-scatter: each rank gets its group's n rows
    total = sum(rows.float() * (r + 1) for r in range(lay.world))
    out = _scatter(monkeypatch, lay, total, n)
    for r, o in enumerate(out):
        assert torch.equal(o, xs[r // lay.tp].float() * sum(range(1, lay.world + 1)))


def test_pad_scope():
    pad, dup = P.Layout(WORLD, TP, True, pad=True), P.Layout(WORLD, TP, True)
    for n in (24, 8, 512, 4):  # divisible: sliced as before
        assert not pad.padded(n) and pad.slice_rows(n) == n
    assert not dup.padded(30) and dup.slice_rows(30) == 30  # moe_pad_rows off: the dup gather
    assert dup.split and P.moe_live_rows(dup, [True] * 8, 30).numel() == WORLD * 30
    assert not P.Layout(TP, TP, False, pad=True).padded(30)  # one TP group: no world gather of groups


def test_config_moe_pad_rows():
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig

    with pytest.raises(AssertionError):
        EngineConfig(moe_pad_rows=True, moe_dispatch="all_to_all")
    assert P.layout_of(EngineConfig(world=32, tp=4, dp_mode="split", moe_pad_rows=True)).pad
