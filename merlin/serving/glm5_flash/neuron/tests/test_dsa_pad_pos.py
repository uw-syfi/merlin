"""glm-agentx-uc-c64 plan 15: the valid rows of a padded prefill chunk do not depend on what the arena holds past the
request's valid end. The arena writes are masked by n_valid, so an earlier request's rows stay there. A padded row at
its own growing position sees them, picks some of those pools, and so changes the pool UNION of its 128-row block: the
valid rows of that block keep their selection, but sum it in another slot order (up to ~1e-3 relative).
`dsa.valid_end_pos` puts every padded row at the last valid row's position, for the pool-union buckets.

8 emulated ranks of the CP-8 striped arena (test_dsa_cp's), fp32 reference kernels: this is about which pools and slots
the kernels are given, not about the kernels' own numerics. The padded rows' hidden states DIFFER from each other (as
they do past the first DSA layer); identical ones all pick the same pools and hide most of the effect. The valid rows of
the mixed block are alike, so they leave padded rows room to add pools of their own to the union."""

import torch

import pytest

from merlin.serving.glm5_flash.neuron.ops import dsa
from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp as CP
from merlin.serving.glm5_flash.neuron.tests.test_dsa_cp import overrides  # noqa: F401 (fixture)

W, C = CP.W, 32768
S = dsa.stripe(W)
NL = 2 * S + 2 * C
START = 30400  # a mid-page start: the chunk spans two arena pages (two ranks)
# form -> (T, n_valid, the own rows of a rank)
FORMS = {"flat": (2048, 1472, lambda T, r: dsa.split_rows(T, W, r)),
         "segmented": (2048, 1472, lambda T, r: dsa.split_rows(T, W, r)),
         "blocks": (512, 320, lambda T, r: dsa.block_dup_rows(T, W, r)),
         "blocks_segmented": (512, 320, lambda T, r: dsa.block_dup_rows(T, W, r)),
         "rowsplit": (512, 320, lambda T, r: list(range(r, T, W)))}


def _setup(monkeypatch, form):
    if form.endswith("segmented"):
        monkeypatch.setattr(dsa, "CP_SEG_FROM_TOKENS", C // 2)
        monkeypatch.setattr(dsa, "CP_SEG_TOKENS", S)
    monkeypatch.setattr(dsa, "PREFILL_UNION_MIN_C", 0)
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG", True)
    monkeypatch.setattr(dsa, "PREFILL_FRONT_LONG_MIN_C", 0)
    monkeypatch.setattr(dsa, "_PREFILL_FRONT_LONG_OVERRIDE", lambda *a, **k: None)  # (a kernel: replaced below)
    monkeypatch.setattr(dsa, "prefill_front_long", CP._device_front(0.0, 11))
    monkeypatch.setattr(dsa, "_ARENA_UNION_T_OVERRIDE", CP._union_t_ref_kernel)
    monkeypatch.setattr(dsa, "_ARENA_UNION_OVERRIDE", CP._union_ref_kernel)


def _chunk(T, nv, seed=5):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, T, 4096, generator=g)
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)
    b0 = nv // 128 * 128
    x[:, b0:nv] = (x[:, b0:b0 + 1].float() + 0.05 * x[:, b0:nv].float()).to(torch.bfloat16)
    return x


def _arena(lo=0, hi=0, seed=99, scale=40.0):
    """The striped arena per rank, logical tokens [lo, hi) replaced by an earlier request's rows (finite garbage)."""
    a = CP._arena(NL, 3)
    g = torch.Generator().manual_seed(seed)
    for k, f in (("lat", 1), ("pk", dsa.KPOOL)):
        t = a[k][lo // f:hi // f]
        t.copy_((torch.randn(t.shape, generator=g) * scale).to(t.dtype))
    return {k: CP._stripe(a[k], W, p) for k, p in (("lat", dsa.ARENA_PAGE), ("pk", dsa.PK_PAGE))}, a


def _step(form, x, nv, arena, end=None):
    """end: `arena_forward`'s input tensor (None: left to the op); START + T - 1: the positions before plan 15."""
    T, _, own = FORMS[form]
    (st, a), coll = arena, CP._Coll(W)
    i32 = lambda v: torch.tensor([v], dtype=torch.int32)  # noqa: E731
    out = CP._run_ranks(lambda r: dsa.arena_forward(
        x, CP._weights(64 // W, r), st["lat"][r], st["pk"][r], a["rik"].clone(), a["rig"].clone(), i32(1), i32(S + r),
        i32(START), i32(nv), C, own_rows=torch.tensor(own(T, r), dtype=torch.int32), mask_gather=coll.ag(r),
        debug=True, coll=(coll.ag(r), coll.rs(r)), end=None if end is None else i32(end)))
    return torch.stack([o["y"][0] for o in out]), out[0]["poolsel"].view(T, C // 4) > 0


@pytest.mark.parametrize("form", list(FORMS))
def test_valid_rows_ignore_stale_rows_past_the_valid_end(overrides, monkeypatch, form):  # noqa: F811
    _setup(monkeypatch, form)
    T, nv, _ = FORMS[form]
    x, vis = _chunk(T, nv), (START + nv) // dsa.KPOOL
    stale = (S + START + nv, S + START + T)  # past the valid end, inside the chunk
    y0, sel0 = _step(form, x, nv, _arena())
    y1, sel1 = _step(form, x, nv, _arena(*stale))
    y2, _ = _step(form, x, nv, _arena(*stale, seed=8, scale=1.0), end=dsa.valid_end(START, nv))  # (the engine's input)
    d = (y1 != y0)[:, :nv].any(-1).any(0).nonzero().view(-1).tolist()
    rel = float(((y1 - y0)[:, :nv].norm(dim=(0, 2)) / y0[:, :nv].norm(dim=(0, 2))).max())
    print(f"{form}: valid rows that move {len(d)} of {nv} {d[:1]}..{d[-1:]}, rel max {rel:.3e}; pools past the valid "
          f"end picked by padded rows {int(sel0[nv:, vis:].sum())} -> {int(sel1[nv:, vis:].sum())}")
    assert torch.equal(sel1[:nv], sel0[:nv])  # (the valid rows' own selection never depended on them)
    assert torch.equal(y1[:, :nv], y0[:, :nv]) and torch.equal(y2[:, :nv], y0[:, :nv])
    assert int(sel0[:, vis:].sum()) == int(sel1[:, vis:].sum()) == 0
    assert torch.equal(y1, y0)  # the padded rows' too


@pytest.mark.parametrize("form", ["flat", "segmented", "blocks"])
def test_control_growing_positions_move_valid_rows(overrides, monkeypatch, form):  # noqa: F811
    """The test above sees the effect: with the former positions the same garbage moves valid rows of the mixed block,
    and only those; without garbage the valid rows of every whole valid block are bitwise the fixed code's."""
    _setup(monkeypatch, form)
    T, nv, _ = FORMS[form]
    x, stale = _chunk(T, nv), (S + START + nv, S + START + T)
    y_fix, sel_fix = _step(form, x, nv, _arena())
    y0, sel0 = _step(form, x, nv, _arena(), end=START + T - 1)
    y1, _ = _step(form, x, nv, _arena(*stale), end=START + T - 1)
    d = (y1 != y0)[:, :nv].any(-1).any(0).nonzero().view(-1).tolist()
    assert d and d[0] >= nv // 128 * 128, d
    assert torch.equal(sel_fix[:nv], sel0[:nv])
    b0 = nv // 128 * 128
    assert torch.equal(y_fix[:, :b0], y0[:, :b0])


def test_full_chunk_and_scan_bucket_unchanged(overrides, monkeypatch):  # noqa: F811
    """A chunk without padded rows is bitwise what it was; a bucket below PREFILL_UNION_MIN_C (the superblock scan: no
    union, each row attends its own mask) never asks for the positions."""
    _setup(monkeypatch, "blocks")
    T = 512
    x = _chunk(T, 320)
    y1, _ = _step("blocks", x, T, _arena())
    y0, _ = _step("blocks", x, T, _arena(), end=START + T - 1)
    assert torch.equal(y1, y0)

    def never(*a):
        raise AssertionError("valid_end_pos on a scan bucket")

    monkeypatch.setattr(dsa, "valid_end_pos", never)
    monkeypatch.setattr(dsa, "PREFILL_UNION_MIN_C", 2 * C)
    monkeypatch.setitem(FORMS, "scan", (T, 320, FORMS["rowsplit"][2]))
    y2, _ = _step("scan", x, 320, _arena())
    y3, _ = _step("scan", x, 320, _arena(S + START + 320, S + START + T))
    assert torch.equal(y2[:, :320], y3[:, :320])


def test_valid_end_pos():
    pos = (100 + torch.arange(8, dtype=torch.int32))[None, :]
    st = torch.tensor([100], dtype=torch.int32)
    for nv, want in ((8, list(range(100, 108))), (3, [100, 101, 102] + [102] * 5), (1, [100] * 8), (0, [100] * 8)):
        got = dsa.valid_end_pos(pos, st, torch.tensor([nv], dtype=torch.int32))
        assert got.dtype == torch.int32 and got.tolist() == [want], nv
        end = torch.tensor([dsa.valid_end(100, nv)], dtype=torch.int32)
        assert torch.equal(dsa.valid_end_pos(pos, None, None, end), got)  # the host's value, the graph's
