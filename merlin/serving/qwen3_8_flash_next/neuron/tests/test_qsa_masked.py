"""QSA round 9 (qsa.md): the masked prefill path, CPU only.

(a) `indexer_select_mask` keeps exactly `_select`'s set (top-512 of the same tie-lowered scores; zero and non-zero
    exact ties; rows with fewer than 512 visible groups; dense buckets);
(b) the NKI kernel `qsa_prefill_attn_masked` under the NKI CPU simulator (LNC2 grid) through `attn_nki_masked` vs the
    fp32 attention of the same set (`_dense_mask`), and vs `attn_torch_dense` (the engine's impl at these buckets);
(c) the engine dispatch: the default `qsa_prefill_attn` ("auto") returns the original front / back functions;
    "nki_masked" switches only for 2048 < C <= 8192 and T a multiple of 256 (a T = 128 chunk keeps the default path).
"""

from __future__ import annotations

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q

try:
    import ml_dtypes
    import nki
    import numpy as np

    HAVE_SIM = True
except ImportError:  # pragma: no cover
    HAVE_SIM = False

TOL = 2e-2  # test_qsa.py TOL_OP


def _scores(T, NG, seed, nonzero_ties=True):
    g = torch.Generator().manual_seed(seed)
    sc = torch.relu(torch.randn(1, T, NG, generator=g)) * (torch.rand(1, T, NG, generator=g) < 0.6)
    sc[..., 5:40] = 0.0  # zero ties (the tie-lowering orders them)
    if nonzero_ties:  # non-zero exact ties (some rows have them at the top-512 boundary)
        sc[..., 100] = sc[..., 101]
        sc[..., 300:310] = sc[..., 299:300]
    return sc


def _reference_group_mask(sc, pos, C):
    """The reference's selection (stable sort: ties to the lower group) as a group mask."""
    from merlin.serving.qwen3_8_flash_next.reference.ops import qsa as ref

    T, NG = sc.shape[1], sc.shape[2]
    toks = ref.indexer_select(sc[0], pos[0], C, Q.RATIO, Q.BUDGET)
    nvis = ((pos[0] + 1) // Q.RATIO)[:, None]
    keep = (toks >= 0) & (toks < Q.RATIO * nvis)
    m = torch.zeros(T, NG + 1, dtype=torch.bool)
    m.scatter_(-1, torch.where(keep, toks // Q.RATIO, NG), True)
    return m[None, :, :NG]


def _base_group_mask(groups, valid, NG):
    ref = torch.zeros(*groups.shape[:2], NG + 1, dtype=torch.bool)
    gv = valid[..., : Q.TOPK_GROUPS * Q.RATIO : Q.RATIO]
    ref.scatter_(-1, torch.where(gv, groups[..., : Q.TOPK_GROUPS].long(), NG), True)
    return ref[..., :NG]


@pytest.mark.parametrize("C,start", [(8192, 7680), (8192, 4096), (8192, 1000), (4096, 3584), (4096, 2048),
                                     (4096, 0), (2048, 1536)])
def test_select_mask_equals_select(C, start):
    """Without non-zero exact ties: the same set as `_select` (torch top-k of the same tie-lowered scores)."""
    T, NG = 512, C // 4
    pos = torch.arange(start, start + T)[None]
    sc = _scores(T, NG, C + start, nonzero_ties=False)
    m = Q.indexer_select_mask(sc, pos)
    g, v = Q.indexer_select(sc, pos)
    assert torch.equal(m, _base_group_mask(g, v, NG))
    nvis = ((pos + 1) // 4).clamp_max(Q.TOPK_GROUPS)
    assert torch.equal(m.sum(-1), nvis)


@pytest.mark.parametrize("C,start", [(8192, 7680), (8192, 1000), (4096, 3584), (4096, 0)])
def test_select_mask_equals_reference(C, start):
    """With zero and non-zero exact ties: the reference's stable-sort set. (torch / NKI top-k give no order among
    non-zero exact ties at the boundary: torch.topk picks a different tied group in some of these rows.)"""
    T, NG = 512, C // 4
    pos = torch.arange(start, start + T)[None]
    sc = _scores(T, NG, C + start)
    assert torch.equal(Q.indexer_select_mask(sc, pos), _reference_group_mask(sc, pos, C))


def test_select_mask_tie_rule():
    """Exact ties at the boundary go to the lower group (reference stable sort)."""
    NG, T = 2048, 1
    sc = torch.zeros(1, T, NG)
    sc[..., :500] = 2.0
    sc[..., 600:700] = 1.0  # 100 tied candidates for 12 slots
    pos = torch.tensor([[8191]])
    m = Q.indexer_select_mask(sc, pos)[0, 0]
    assert m[:500].all() and m[600:612].all() and not m[612:700].any() and m.sum() == 512


@pytest.mark.skipif(not HAVE_SIM, reason="needs nki (CPU simulator)")
@pytest.mark.parametrize("C,start,T", [(8192, 7680, 512), (8192, 1000, 512), (4096, 3584, 256), (4096, 0, 512),
                                       (8192, 1900, 256)])
def test_select_kernel_simulated(C, start, T, monkeypatch):
    """The select kernel (NKI simulator, LNC2) gives `indexer_select_mask`'s set, ties included."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_select_nki import qsa_select_mask

    pos = torch.arange(start, start + T)[None]
    sc = _scores(T, C // 4, C + start + T)
    f = nki.simulate(nki.jit(qsa_select_mask))[2]
    monkeypatch.setattr(Q, "_SELECT_MASK", {2: lambda v, s: torch.from_numpy(
        np.asarray(f(v.numpy(), s.numpy())).astype(np.float32))})
    m = Q.indexer_select_mask_nki(sc, pos)
    assert torch.equal(m, Q.indexer_select_mask(sc, pos))
    assert torch.equal(m, _reference_group_mask(sc, pos, C))


def test_masked_trips():
    pos = torch.arange(1000, 1512)
    assert Q.masked_trips(pos, 4).view(-1).tolist() == [1, 1, 1, 1]
    pos = torch.arange(1900, 2412)
    assert Q.masked_trips(pos, 4).view(-1).tolist() == [1, 2, 2, 2]
    pos = torch.arange(7680, 8192)
    assert Q.masked_trips(pos, 4).view(-1).tolist() == [4, 4, 4, 4]


def test_engine_dispatch():
    cache = {"k": torch.zeros(4, Q.BLOCK_SIZE, 1, Q.HEAD_DIM)}
    env = {"positions": torch.arange(512), "qsa_cache.L3": cache}
    for C, on in ((2048, False), (4096, True), (8192, True), (16384, False)):
        env["block_table"] = torch.zeros(C // Q.BLOCK_SIZE, dtype=torch.int32)
        assert Q.prefill_front_fn({}, env, "L3") is Q.qsa_prefill_front
        assert Q.prefill_back_fn({"qsa_prefill_attn": "auto"}, env, "L3") is Q.qsa_prefill_back
        imp = {"qsa_prefill_attn": "nki_masked"}
        assert (Q.prefill_front_fn(imp, env, "L3") is Q.qsa_prefill_front_masked) == on
        assert (Q.prefill_back_fn(imp, env, "L3") is Q._back_masked_as_back) == on
    env["qsa_cache.L3"] = {"k": torch.zeros(4, Q.BLOCK_SIZE, 2, Q.HEAD_DIM)}  # tp1: 2 KV heads -> off
    assert Q.prefill_front_fn({"qsa_prefill_attn": "nki_masked"}, env, "L3") is Q.qsa_prefill_front


@pytest.mark.parametrize("T,on", [(128, False), (384, False), (256, True), (512, True)])
@pytest.mark.parametrize("C", [4096, 8192])
def test_engine_dispatch_chunk_rows(C, T, on):
    """The select kernel takes T in multiples of 256 (128-row tiles x its 2 LNC2 programs): profile A's T = 128 prefill
    bucket (warmed up at C = 4096 / 8192) keeps the default front / back under "nki_masked" instead of failing the
    kernel's assert."""
    env = {"positions": torch.arange(T), "qsa_cache.L3": {"k": torch.zeros(4, Q.BLOCK_SIZE, 1, Q.HEAD_DIM)},
           "block_table": torch.zeros(C // Q.BLOCK_SIZE, dtype=torch.int32)}
    imp = {"qsa_prefill_attn": "nki_masked"}
    assert Q.masked_prefill_ok(C, T, 1) == on
    assert Q.prefill_front_fn(imp, env, "L3") is (Q.qsa_prefill_front_masked if on else Q.qsa_prefill_front)
    assert Q.prefill_back_fn(imp, env, "L3") is (Q._back_masked_as_back if on else Q.qsa_prefill_back)


def _np(x):
    if x.dtype == torch.bfloat16:
        return x.float().numpy().astype(ml_dtypes.bfloat16)
    return x.numpy()


@pytest.mark.skipif(not HAVE_SIM, reason="needs nki (CPU simulator)")
@pytest.mark.parametrize("C,T,start", [(4096, 512, 3584), (8192, 512, 7680), (8192, 256, 1000), (8192, 128, 4000),
                                       (4096, 128, 0)])
def test_masked_kernel_simulated(C, T, start, monkeypatch):
    from merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_prefill_nki import qsa_prefill_attn_masked

    g = torch.Generator().manual_seed(C + T + start)
    H = 6
    pos = torch.arange(start, start + T)[None]
    sc = _scores(T, C // 4, start, nonzero_ties=False)  # torch top-k set == the mask (see above)
    groups, valid = Q.indexer_select(sc, pos)
    gmask = Q.indexer_select_mask(sc, pos).to(torch.bfloat16)
    nb = C // Q.BLOCK_SIZE
    cache = Q.new_cache(nb + 8, 1)
    for t in cache.values():
        t.copy_(torch.randn(t.shape, generator=g).to(t.dtype))
    bt = torch.randperm(nb + 7, generator=g)[:nb] + 1
    q = torch.randn(T, H, Q.HEAD_DIM, generator=g).to(torch.bfloat16)

    f = nki.simulate(nki.jit(qsa_prefill_attn_masked))[2]
    monkeypatch.setattr(Q, "_MASKED_ATTN", {2: lambda *a: torch.from_numpy(
        np.asarray(f(*[_np(x) for x in a])).astype(np.float32))})
    out = Q.attn_nki_masked(q, cache, bt, pos[0], gmask, Q.masked_aux(pos[0])).float()
    dense = Q.attn_torch_dense(q[None], cache, bt[None], pos, groups, valid)[0].float()
    dm = Q._dense_mask(pos, groups, valid, C)[0]
    K = Q.gather_context(cache["k"], bt[None])[0, :, 0].float()
    V = Q.gather_context(cache["v"], bt[None])[0, :, 0].float()
    lg = (torch.einsum("thd,sd->ths", q.float(), K) / 16).masked_fill(~dm[:, None, :], -1e30)
    r32 = torch.einsum("ths,sd->thd", torch.softmax(lg, -1), V)
    rel = ((out - r32).norm() / r32.norm()).item()
    rel_dense = ((dense - r32).norm() / r32.norm()).item()
    rowmax = ((out - r32).norm(dim=-1) / r32.norm(dim=-1)).max().item()
    assert torch.isfinite(out).all()
    assert rel < TOL and rowmax < TOL, (rel, rowmax)
    assert rel <= 1.2 * rel_dense, (rel, rel_dense)  # not materially worse than the engine's torch_dense
