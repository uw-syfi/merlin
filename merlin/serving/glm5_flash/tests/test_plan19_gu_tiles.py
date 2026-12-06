"""Plan 19 (CPU, fast): the local experts' gate|up stored in [128 x 4 KiB] tiles (`moe.relayout_gu`).

- the relayout is a bijection of whole runs with the documented element map, and `unrelayout_gu` inverts it;
- the layout helpers: `tile_gu` marks the dict (and keeps plan 14's decode views on the 10-slot stack), `gu_tiles`
  passes a marked shard's tensor without a copy, `gu_natural` undoes the tiles, a second `tile_gu` refuses;
- every kernel module reads the same tile height as moe.GU_TILE_ROWS, and no gate|up DMA reads the input-major form
  in the tile readers (on this tree, plan 32 without plan 13's slot kernels: the decode kernel `moe_fp8_rows_tkg`,
  which is the engine's only decode kernel here, and the prefill kernel with all its entry points); the input-major
  controls (round 4's kernel args, cte_hybrid) undo the tiles in-graph;
- `routed_dense_local` refuses a tiled shard, and the service's engine never routes an FFN call to it: every FFN row
  count it can launch (dp x decode bucket, dp x prefill chunk) is a decode-kernel or a prefill-kernel size.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from merlin.serving.glm5_flash.neuron.ops import moe

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "neuron/ops"


def _rand_fp8(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, shape, generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)


@pytest.mark.parametrize("E,H,I", [(2, 512, 512), (1, 4096, 2048)])
def test_relayout_is_a_bijection_with_the_documented_map(E, H, I):
    w = _rand_fp8(E, H, 2 * I, seed=H)
    t = moe.relayout_gu(w)
    assert t.shape == w.shape and t.dtype == w.dtype
    assert torch.equal(moe.unrelayout_gu(t).view(torch.uint8), w.view(torch.uint8))
    assert torch.equal(torch.sort(t.view(torch.uint8).flatten())[0], torch.sort(w.view(torch.uint8).flatten())[0])
    R, P, ih = moe.GU_TILE_ROWS, 128, I // moe.GU_PROGS
    flat, old = t.view(torch.uint8).reshape(E, -1), w.view(torch.uint8)
    run = R * 2 * ih
    g = torch.Generator().manual_seed(1)
    for _ in range(64):
        e, p, j = int(torch.randint(E, (1,), generator=g)), int(torch.randint(2, (1,), generator=g)), \
            int(torch.randint(H // P // R, (1,), generator=g))
        k, kk, gg = int(torch.randint(P, (1,), generator=g)), int(torch.randint(R, (1,), generator=g)), \
            int(torch.randint(2, (1,), generator=g))
        i = int(torch.randint(ih, (1,), generator=g))
        fi = p * (H * 2 * I // 2) + j * P * run + k * run + kk * 2 * ih + gg * ih + i
        assert int(flat[e, fi]) == int(old[e, (j * R + kk) * P + k, gg * I + p * ih + i])


def test_layout_helpers():
    w10 = _rand_fp8(10, 512, 1024, seed=3)
    w = {"w_gu10": w10, "w_gu": w10[:9], "w_dn": torch.zeros(1)}
    t = moe.tile_gu(w)
    assert moe.gu_is_tiled(t) and not moe.gu_is_tiled(w) and t[moe.GU_TILED] == moe.GU_TILE_ROWS
    assert t["w_gu"].data_ptr() == t["w_gu10"].data_ptr() and t["w_gu"].shape[0] == 9  # plan 14's view kept
    assert torch.equal(moe.gu_natural(t).view(torch.uint8), w10[:9].view(torch.uint8))
    assert moe.gu_tiles(t) is t["w_gu"]  # a marked shard: no copy
    assert torch.equal(moe.gu_tiles({"w_gu": w10}).view(torch.uint8), moe.relayout_gu(w10).view(torch.uint8))
    with pytest.raises(ValueError, match="already tiled"):
        moe.tile_gu(t)
    pw = moe.prefill_weights({**t, "w_gu_s10": 1, "w_dn10": 2, "w_dn_s10": 3})
    assert moe.gu_is_tiled(pw) and pw["w_gu"] is t["w_gu10"]


def test_every_tile_reader_uses_the_same_tile_height():
    # plan 32: plan 13's slot kernels (moe_fp8_slots_nki.py) are not on this tree; the retained decode kernel is
    # the engine's decode kernel at every M
    assert not (OPS / "moe_fp8_slots_nki.py").exists()
    for f in ("moe_fp8_nki.py", "moe_fp8_prefill_nki.py"):
        src = (OPS / f).read_text()
        assert re.search(rf"^GU_R = {moe.GU_TILE_ROWS}\b", src, re.M), f
    act = (OPS / "moe_fp8_nki.py").read_text()
    assert "src=wg.ap(pattern=[[I2, PMAX], [1, Ih]]" not in act and "[[GU_RUN, PMAX], [1, GU_RUN]]" in act
    assert "queues = (nisa.engine.sync, nisa.engine.sync)" in act
    msrc = (OPS / "moe.py").read_text()
    assert "wg = gu_natural(w) if r4 else gu_tiles(w)" in msrc  # round 4's control untiles, the decode kernel tiles
    assert "gu = dequant_blk(gu_natural(w), w[\"w_gu_s\"], x.dtype)" in msrc  # cte_hybrid control untiles in-graph
    assert "gu_tiles(w).reshape(EL, -1)" in msrc  # the prefill kernel's args
    pf = (OPS / "moe_fp8_prefill_nki.py").read_text()
    assert "[[I2, PMAX], [PMAX * I2, KBD], [I, 2], [1, SG]]" not in pf and "[Ih, 2 * GU_R]" in pf


def test_dense_local_refuses_a_tiled_shard():
    w = moe.tile_gu({"w_gu": _rand_fp8(1, 512, 512), "w_gu_s": torch.ones(1, 4, 4), "w_dn": _rand_fp8(1, 256, 512),
                     "w_dn_s": torch.ones(1, 2, 4)})
    with pytest.raises(ValueError, match="tiles"):
        moe.routed_dense_local(torch.zeros(4, 512, dtype=torch.bfloat16), torch.zeros(4, 1), w)


def test_the_service_engine_never_routes_to_dense_local(monkeypatch):
    from merlin.serving.glm5_flash.service import settings as S

    ecfg = S.engine_config(world=32, tp=8)
    rows = sorted({ecfg.dp * b for b in ecfg.decode_buckets} | {ecfg.dp * b for b in ecfg.prefill_buckets})
    assert rows == [32, 64, 32768], rows  # FFN rows = all-gathered over the world: dp groups x the step's bucket (plan 41: 8192)
    calls = []
    for name in ("ffn_fp8_active", "ffn_dense_local", "ffn_fp8_prefill"):  # plan 32: no plan-13 ffn_fp8_decode
        monkeypatch.setattr(moe, name, lambda x, w, _n=name: calls.append((_n, x.shape[0])))
    w = {"gate": None, "w_gu": torch.empty(9, 1, 1)}
    for M in rows:
        moe.ffn_auto(torch.empty(M, 1), w)
    assert calls == [("ffn_fp8_active", 32), ("ffn_fp8_active", 64), ("ffn_fp8_prefill", 32768)], calls
    for kind, b, _ in S.warm_shapes(ecfg):  # every shape the scheduler can launch has one of those row counts
        assert ecfg.dp * b in rows, (kind, b)


def test_every_tile_reading_entry_point_changed_its_own_source():
    """libtorch_neuronx_lite's NKI compile cache keys a kernel by its entry function's OWN source (file basename,
    qualname, `inspect.getsource(func)`), not by the helpers it calls: an entry point that only wraps `_slots2` /
    `moe_fp8_prefill` would load the input-major kernel compiled before plan 19 from a persistent cache
    (NEURON_LIBTORCH_CACHE_ROOT, the task image's /cache/libtorch) and read the tiles wrongly. Every entry point that
    reads the tiles names GU_R in its own source."""
    import ast

    for f, pat in (("moe_fp8_nki.py", r"moe_fp8_rows_tkg$"),
                   ("moe_fp8_prefill_nki.py", r"moe_fp8_prefill(_ip\w*)?$")):
        src = (OPS / f).read_text()
        fns = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and re.match(pat, n.name)]
        assert fns, f
        for n in fns:
            assert "GU_R" in ast.get_source_segment(src, n), (f, n.name)
