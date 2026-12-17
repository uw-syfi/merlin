"""QSA radix select kernel (`ops/qsa_decode_select_nki.py`) in the NKI CPU simulator: the selected id SET equals a stable
descending sort's top-512 (ties -> lower ids) on decode-shaped masked indexer scores, including heavy ties, the
zero-score tie-eps regime, rows with fewer than 512 visible groups, negative / tiny values and partial row tiles.

    python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_decode_select_nki.py -q
"""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_decode_select_nki import qsa_topk_radix, select_consts  # noqa: E402

K = Q.TOPK_GROUPS


def _consts():
    import ml_dtypes

    g, l = select_consts()
    return (g.float().numpy().astype(ml_dtypes.bfloat16), l.float().numpy().astype(ml_dtypes.bfloat16))


def _ref(x, k=K):
    return np.sort(np.argsort(-x, axis=-1, kind="stable")[:, :k], axis=-1)


def _run(x, grid=2):
    g, l = _consts()
    out = nki.simulate(nki.jit(qsa_topk_radix))[grid](x, g, l, K)
    return np.sort(np.asarray(out), axis=-1)


def _masked(scores, positions):
    """The masked scores `qsa._select` hands to the top-k (visibility + zero-tie eps)."""
    s = torch.from_numpy(scores)
    NG = s.shape[-1]
    vis = (torch.from_numpy(positions).long() + 1) // Q.RATIO
    col = torch.arange(NG)
    return torch.where(col[None] < vis[:, None], s - col.float()[None] * Q._TIE_EPS,
                       torch.full_like(s, Q._NEG)).numpy()


def _decode_scores(R, NG, seed):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((R, Q.IDX_HEADS, Q.IDX_DIM)).astype(np.float32)
    c = rng.standard_normal((NG, Q.IDX_DIM)).astype(np.float32)
    return (np.maximum(np.einsum("rhd,nd->rhn", q, c), 0).sum(1) / np.sqrt(Q.IDX_DIM)).astype(np.float32)


@pytest.mark.parametrize("R,NG", [(8, 4096), (8, 2048), (16, 8192), (12, 1024)])
def test_radix_decode_scores(R, NG):
    sc = _decode_scores(R, NG, R + NG)
    pos = np.array([(NG * 4) // 2 + 37 * r for r in range(R)], dtype=np.int64)
    pos[0] = 1000  # 250 visible groups: fewer than 512 -> invisible -1e30 ties fill the tail
    pos[1] = 4 * 512 - 1  # exactly 512 visible
    x = _masked(sc, pos)
    assert np.array_equal(_run(x), _ref(x))


def test_radix_ties_and_signs():
    rng = np.random.default_rng(0)
    R, NG = 8, 4096
    x = rng.random((R, NG), dtype=np.float32) * 3
    pos = np.array([8703, 8704, 8705, 8706, 1203, 2047, 2051, 16383])
    x = _masked(x, pos)
    col = np.arange(NG)
    x[1, :1000] = (0.0 - col[:1000] * 1e-30).astype(np.float32)  # zero scores: tie eps order
    x[2, 100:1100] = 0.5  # 1000-way exact tie across the threshold
    x[3] = np.round(x[3] * 4) / 4  # few distinct values
    x[7] = (rng.standard_normal(NG) * 1e3).astype(np.float32)  # negative threshold
    assert np.array_equal(_run(x), _ref(x))
    assert np.array_equal(_run(x, grid=1), _ref(x))


def test_select_impl_cpu_fallback_matches_torch():
    """Without the device kernel (CPU host) `indexer_select_radix` falls back to the rotational path; the impl is
    registered and keeps the select output format."""
    assert "nki_radix" in Q.SELECT_IMPLS
    sc = torch.from_numpy(_decode_scores(8, 1024, 3))[:, None]
    pos = torch.full((8, 1), 3000)
    if Q._RADIX is None:
        try:
            g, v = Q.indexer_select_radix(sc, pos)
        except ImportError:
            pytest.skip("vllm_neuron not importable: rotational fallback unavailable on this host")
        g0, v0 = Q.indexer_select(sc, pos)
        assert g.shape == g0.shape and v.shape == v0.shape


def _v_rows(R, NG, seed):
    """[R, NG] fp32 masked decode scores for `qsa_topk512v` (all visible) with tie / sign classes on some rows."""
    sc = _decode_scores(R, NG, seed)
    x = _masked(sc, np.full(R, 4 * NG + 3, dtype=np.int64))
    rng = np.random.default_rng(seed)
    x[1, rng.permutation(NG)[:400]] = np.sort(x[1])[::-1][480]       # 400 exact ties over the 512th value
    x[2] = -(rng.random(NG, dtype=np.float32) + 1)                    # all negative
    x[3] = (0.0 - np.arange(NG) * Q._TIE_EPS).astype(np.float32)     # zero scores: the tie-eps order
    x[4, : NG // 2] = Q._NEG                                          # half invisible
    return np.ascontiguousarray(x, dtype=np.float32)


@pytest.mark.parametrize("R,NG", [(24, 32768), (24, 16384)])
def test_topk512v_birsim(R, NG, tmp_path, monkeypatch):
    """`qsa_topk512v` compiled by neuronx-cc to a trn2 LNC2 NEFF and run in BIRSim: the stable top-512 set and the
    values x[r, id] bit for bit, at the 16-chip layout's decode shape (24 rows; NL 32,768 = the 262k bucket at
    kv_shards 2: ids >= 16,384 need `_values`' third 7-bit digit; two digits returned x[r, id - 16,384])."""
    import shutil

    try:
        from nki.framework.compiled import StandaloneKernel
    except ImportError:
        pytest.skip("no nki StandaloneKernel (BIRSim)")
    if shutil.which("neuronx-cc") is None:
        pytest.skip("neuronx-cc not installed")
    from merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_decode_select_nki import qsa_topk512v

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.chdir(tmp_path)  # neuronx-cc writes its log into the working directory
    x = _v_rows(R, NG, seed=R + NG)
    k = nki.jit(qsa_topk512v)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=True,
                                           artifacts_dir=str(tmp_path))
    idx, val = (np.asarray(a) for a in k[2](x))
    assert np.array_equal(np.sort(idx, axis=-1), _ref(x))
    want = np.take_along_axis(x, idx.astype(np.int64), axis=-1)
    assert np.array_equal(val.view(np.int32), want.view(np.int32))
    assert int(idx.max()) >= NG // 2  # ids in the upper half are exercised
