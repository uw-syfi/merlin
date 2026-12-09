"""nkilib DeepSeek-V3 router configured as Ergo's router (NKI simulator) against `moe.router`."""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

from merlin.serving.ergo.neuron.ops import moe  # noqa: E402


@pytest.mark.parametrize("T", [1, 8, 32])
def test_router_kernel_matches(T):
    from nkilib.experimental.deepseek_v32.deepseek_v3_router import RouterOutputs, deepseek_v3_router

    g = torch.Generator().manual_seed(T)
    x = torch.randn(T, moe.H, generator=g).to(torch.bfloat16)
    gate = (torch.randn(moe.H, moe.E, generator=g) * 0.02).to(torch.bfloat16)
    bias = torch.randn(moe.E, generator=g) * 0.05
    w_ref, ids_ref = moe.router(x, gate, bias)
    ra = moe.router_kernel_args(gate, bias)
    tw, ti = nki.simulate(deepseek_v3_router)[2](x.float().numpy(), ra["router_weight"].numpy(),
                                                  ra["e_score_correction_bias"].numpy(), outputs=RouterOutputs.TOPK,
                                                  **moe.ROUTER_KERNEL_KW)
    tw = torch.from_numpy(np.asarray(tw, dtype=np.float32)).to(torch.bfloat16).float()
    ti = torch.from_numpy(np.asarray(ti).astype(np.int64))
    for t in range(T):
        assert set(ti[t].tolist()) == set(ids_ref[t].tolist())
        order_k, order_r = ti[t].argsort(), ids_ref[t].argsort()
        assert torch.equal(tw[t][order_k], w_ref[t][order_r]) or torch.allclose(tw[t][order_k], w_ref[t][order_r],
                                                                                 rtol=8e-3)


@pytest.mark.parametrize("T", [1, 5, 32, 128])
def test_ergo_router_kernel(T):
    from merlin.serving.ergo.neuron.ops.moe_router_nki import ergo_router
    import ml_dtypes

    g = torch.Generator().manual_seed(100 + T)
    x = torch.randn(T, moe.H, generator=g).to(torch.bfloat16)
    gate = (torch.randn(moe.H, moe.E, generator=g) * 0.02).to(torch.bfloat16)
    bias = torch.randn(moe.E, generator=g) * 0.05
    w_ref, ids_ref = moe.router(x, gate, bias)
    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    w8, ids, aff = nki.simulate(nki.jit(ergo_router))[2](bf(x), bf(moe.router_gate_blocked(gate)),
                                                         moe.router_bias_rep(bias).numpy(), with_aff=True)
    w8 = torch.from_numpy(np.asarray(w8, dtype=np.float32))
    ids = torch.from_numpy(np.asarray(ids).astype(np.int64))
    aff = torch.from_numpy(np.asarray(aff, dtype=np.float32))
    dense_ref = torch.zeros(T, moe.E).scatter_(1, ids_ref, w_ref)
    n_diff = 0
    for t in range(T):
        assert set(ids[t].tolist()) == set(ids_ref[t].tolist())
        n_diff += int((aff[t] != dense_ref[t]).sum())
        assert torch.equal(w8[t], aff[t][ids[t]])
    assert n_diff <= max(1, T // 8), n_diff  # reciprocal-multiply vs divide: rare 1-ulp bf16 differences


@pytest.mark.parametrize("T", [300, 256])
def test_ergo_router_rows_kernel(T):
    """Prefill router over many rows (gate in SBUF once, 128-row tiles split over the LNC programs) == moe.router."""
    from merlin.serving.ergo.neuron.ops.moe_router_nki import ergo_router_rows
    import ml_dtypes

    g = torch.Generator().manual_seed(200 + T)
    x = torch.randn(T, moe.H, generator=g).to(torch.bfloat16)
    gate = (torch.randn(moe.H, moe.E, generator=g) * 0.02).to(torch.bfloat16)
    bias = torch.randn(moe.E, generator=g) * 0.05
    w_ref, ids_ref = moe.router(x, gate, bias)
    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    w8, ids = nki.simulate(nki.jit(ergo_router_rows))[2](bf(x), bf(moe.router_gate_blocked(gate)),
                                                          moe.router_bias_rep(bias).numpy())
    w8 = torch.from_numpy(np.asarray(w8, dtype=np.float32))
    ids = torch.from_numpy(np.asarray(ids).astype(np.int64))
    n_diff = 0
    for t in range(T):
        assert set(ids[t].tolist()) == set(ids_ref[t].tolist()), t
        d = dict(zip(ids_ref[t].tolist(), w_ref[t].tolist()))
        n_diff += sum(abs(float(w8[t, k]) - d[int(ids[t, k])]) > 1e-6 for k in range(8))
    assert n_diff <= max(1, T // 8), n_diff


@pytest.mark.parametrize("mode", ["none", "small"])
def test_ergo_router_static_dge_modes_equal(mode, monkeypatch):
    """ERGO_MOE_STATIC_DGE (issue #79) changes DMA descriptor generation only: outputs equal the default mode's.
    (The simulator checks the dma_copy arguments are valid, e.g. no trigger queue with dge_mode=none; the device
    A/B in moe_dge.py's docstring checked bitwise equality on Trn2.)"""
    from merlin.serving.ergo.neuron.ops import moe_dge
    from merlin.serving.ergo.neuron.ops.moe_router_nki import ergo_router, ergo_router_rows
    import ml_dtypes

    g = torch.Generator().manual_seed(7)
    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    gate = bf(moe.router_gate_blocked((torch.randn(moe.H, moe.E, generator=g) * 0.02).to(torch.bfloat16)))
    bias = moe.router_bias_rep(torch.randn(moe.E, generator=g) * 0.05).numpy()
    for fn, T in ((ergo_router, 8), (ergo_router_rows, 256)):
        x = bf(torch.randn(T, moe.H, generator=g).to(torch.bfloat16))
        outs = {}
        for m in ("", mode):
            monkeypatch.setattr(moe_dge, "STATIC_DGE", m)
            outs[m] = [np.asarray(o) for o in nki.simulate(nki.jit(fn))[2](x, gate, bias)]
        for a, b in zip(outs[""], outs[mode]):
            assert np.array_equal(a, b)
