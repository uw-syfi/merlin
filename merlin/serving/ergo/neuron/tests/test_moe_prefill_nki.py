"""`moe_prefill_nki.moe_ep_prefill` (NKI simulator, LNC2) + `moe.ep_prefill_tables` against the fp32 emulation."""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

from merlin.serving.ergo.neuron.ops import moe, moe_layout  # noqa: E402
from merlin.serving.ergo.neuron.tests.test_moe_ep_nki import routed_ref  # noqa: E402
from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2  # noqa: E402

bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
f8 = lambda t: t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3)  # noqa: E731


@pytest.mark.parametrize("T,seed,qb,Hd", [(150, 0, False, 2048), (40, 1, False, 2048), (40, 2, True, 4096)])
def test_moe_ep_prefill_sim(T, seed, qb, Hd):
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import moe_ep_prefill

    g = torch.Generator().manual_seed(seed)
    I, E, E_L, k = 512, 8, 3, 4
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    local = torch.tensor([1, 4, 6])
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-12, hi=-8), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    W = 8
    tb = moe.ep_prefill_tables(ids, w, local, W)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nprog=2, qblocked=qb)
    xa = torch.cat([x, torch.zeros(1, Hd, dtype=torch.bfloat16)])
    o = nki.simulate(nki.jit(moe_ep_prefill))[2](bf(xa), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]),
                                                  dn_s.numpy(), nw.numpy(), tb["item_e"].numpy(),
                                                  tb["item_src"].numpy(), tb["n_items"].numpy(), dn_qb=qb)
    o = torch.from_numpy(np.asarray(o).view(np.uint16).astype(np.int32)).to(torch.int16).view(torch.bfloat16)
    got = moe.ep_prefill_combine_ref(o.reshape(W * 128, Hd), tb["slot_tok"], tb["slot_w"], T)
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    err = ((got - ref).norm() / ref.norm()).item()
    assert err < 5e-3, err


@pytest.mark.parametrize("skewed,pb,xe", [(False, False, False), (True, False, False), (True, True, False),
                                         (False, False, True), (True, True, True)])
def test_moe_ep_prefill_dense_sim(skewed, pb, xe):
    """Dense combine mode: weighted route rows added into per-program fp32 planes (DMA RMW scatter); the sum of the
    planes == the routed reference of this rank's experts for every token."""
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import moe_ep_prefill

    g = torch.Generator().manual_seed(9)
    T, Hd, I, E, E_L, k = 150, 2048, 256, 8, 3, 4
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    if skewed:
        ids[:] = torch.tensor([1, 4, 6, 0])  # every token hits all 3 local experts: 2 items each, same rows
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    local = torch.tensor([1, 4, 6])
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-12, hi=-8), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    W = E_L + -(-T * E_L // 128)
    tb = moe.ep_prefill_tables(ids, w, local, W)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nprog=2)
    xa = torch.cat([x, torch.zeros(1, Hd, dtype=torch.bfloat16)])
    o = nki.simulate(nki.jit(moe_ep_prefill))[2](bf(x if xe else xa), f8(ka["up"]), ka["up_s2t"].numpy(),
                                                  f8(ka["down"]), dn_s.numpy(), nw.numpy(), tb["item_e"].numpy(),
                                                  tb["item_src"].numpy(), tb["n_items"].numpy(),
                                                  slot_w=tb["slot_w"].view(W, 128).numpy(), planes_bf16=pb,
                                                  x_exact=xe)
    o = np.asarray(o)
    if pb:
        o = torch.from_numpy(o.view(np.uint16).astype(np.int32)).to(torch.int16).view(torch.bfloat16).float()
    else:
        o = torch.from_numpy(o.astype(np.float32))
    o = o.view(2, T + 1, Hd)
    got = o[:, :T].sum(0)
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    err = ((got - ref).norm() / ref.norm()).item()
    assert err < 5e-3, err


def _dense_planes(x, ids, w, local, ka, dn_s, nw, W, det, pb=True):
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import moe_ep_prefill
    T, Hd = x.shape
    tb = moe.prefill_tables_dev(ids, w, None, None, None, local, 0, 1, W, 0, det=det)
    o = nki.simulate(nki.jit(moe_ep_prefill))[2](bf(x), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]),
                                                  dn_s.numpy(), nw.numpy(), tb["item_e"].numpy(),
                                                  tb["item_src"].numpy(), tb["n_items"].numpy(),
                                                  slot_w=tb["slot_w"].numpy(), planes_bf16=pb, x_exact=True)
    o = np.asarray(o)
    if pb:
        o = torch.from_numpy(o.view(np.uint16).astype(np.int32)).to(torch.int16).view(torch.bfloat16).float()
    else:
        o = torch.from_numpy(o.astype(np.float32))
    o = o.view(2, T + 1, Hd)
    return o[0, :T] + o[1, :T], tb


@pytest.mark.parametrize("E_L", [4, 3])
def test_prefill_det_tables_batch_independent_sim(E_L):
    """det tables (expert e -> LNC program e % 2, expert order, equal padded trip counts): a token's routed output
    with bf16 planes is BITWISE the same whatever else is in the batch, and matches the reference."""
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
    g = torch.Generator().manual_seed(17)
    Hd, I, E, k = 2048, 256, 16, 4
    local = torch.tensor([1, 4, 6, 7][:E_L])
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-12, hi=-8), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nprog=2)
    x0 = torch.randn(40, Hd, generator=g).to(torch.bfloat16)
    ids0 = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(40)])
    ids0[:, :2] = torch.tensor([1, 4])
    ids0[:20, 2] = 6
    w0 = (torch.rand(40, k, generator=g) + 0.2).to(torch.bfloat16).float()
    outs = []
    others = [e for e in range(E) if e != 4]
    for T, skew in ((150, False), (200, True)):
        xr = torch.randn(T - 40, Hd, generator=g).to(torch.bfloat16)
        if skew:
            idr = torch.stack([torch.cat([torch.tensor([4]), torch.tensor(others)[torch.randperm(E - 1,
                                                                                              generator=g)[:k - 1]]])
                               for _ in range(T - 40)])
        else:
            idr = torch.stack([torch.tensor(others)[torch.randperm(E - 1, generator=g)[:k]] for _ in range(T - 40)])
        wr = (torch.rand(T - 40, k, generator=g) + 0.2).to(torch.bfloat16).float()
        x, ids, w = torch.cat([xr, x0]), torch.cat([idr, ids0]), torch.cat([wr, w0])  # probe rows LAST
        W, _ = prefill_capacity_static(T, E_L, 1, 1, K=k)
        got, tb = _dense_planes(x, ids, w, local, ka, dn_s, nw, W, det=True)
        n = tb["n_items"]
        assert int(n[0]) == int(n[1])
        ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
        assert ((got - ref).norm() / ref.norm()).item() < 1e-2
        outs.append(got[-40:])
    assert torch.equal(outs[0], outs[1])


@pytest.mark.parametrize("T,E_L,mode", [(40, 4, "uniform"), (150, 3, "skew"), (256, 4, "empty_odd"), (140, 4, "all_empty")])
def test_prefill_tables_nki_bitwise_sim(T, E_L, mode):
    """`prefill_tables_kernel` matches `moe.prefill_tables_dev(..., det=True)` bitwise."""
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
    from merlin.serving.ergo.neuron.ops.moe_prefill_tables_nki import prefill_tables_kernel

    g = torch.Generator().manual_seed(23)
    E, K = 16, 8
    local = torch.tensor([1, 4, 6, 7][:E_L], dtype=torch.int64)
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)])
    if mode == "skew":
        ids[:80, :2] = torch.tensor([1, 6])
    elif mode == "empty_odd":
        ids[ids == local[1]] = 0
        if E_L >= 4:
            ids[ids == local[3]] = 0
    elif mode == "all_empty":
        ids.fill_(0)
    w = (torch.rand(T, K, generator=g) + 0.2).to(torch.bfloat16).float()
    ids[-5:] = -1
    w[-5:] = 0.0
    W, _ = prefill_capacity_static(T, E_L, 1, 1, K=K)
    ref = moe.prefill_tables_dev(ids, w, None, None, None, local, 0, 1, W, 0, det=True)
    lrep = local.float().view(1, E_L).expand(128, E_L).contiguous().numpy()

    out = nki.simulate(nki.jit(prefill_tables_kernel))[2](
        ids.to(torch.int32).numpy(), w.numpy(), lrep, W=W
    )
    ie, isrc, ni, sw = [torch.from_numpy(np.asarray(x)) for x in out]
    assert torch.equal(ie, ref["item_e"])
    assert torch.equal(isrc, ref["item_src"])
    assert torch.equal(ni, ref["n_items"])
    assert torch.equal(sw, ref["slot_w"])


@pytest.mark.parametrize("E_L,mode,qb", [(4, "skew", True), (3, "skew", False), (4, "empty_odd", True), (4, "all_empty", True)])
def test_moe_ep_prefill_opt_bitwise_sim(E_L, mode, qb):
    """Optimized 8 KiB HWDGE + prefetch_x path + NKI tables is bitwise identical to baseline 2 KiB path."""
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import moe_ep_prefill
    from merlin.serving.ergo.neuron.ops.moe_prefill_tables_nki import prefill_tables_kernel

    g = torch.Generator().manual_seed(31)
    T, Hd, I, E, k = 160, 2048, 256, 16, 4
    local = torch.tensor([1, 4, 6, 7][:E_L], dtype=torch.int64)
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    if mode == "skew":
        ids[:80, :2] = torch.tensor([1, 6])
        if E_L >= 4:
            ids[:60, 2:4] = torch.tensor([4, 7])
    elif mode == "empty_odd":
        ids[ids == local[1]] = 0
        if E_L >= 4:
            ids[ids == local[3]] = 0
    elif mode == "all_empty":
        ids.fill_(0)
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-12, hi=-8), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nprog=2, qblocked=qb)
    W, _ = prefill_capacity_static(T, E_L, 1, 1, K=k)
    lrep = local.float().view(1, E_L).expand(128, E_L).contiguous().numpy()

    ie, isrc, ni, sw = nki.simulate(nki.jit(prefill_tables_kernel))[2](
        ids.to(torch.int32).numpy(), w.numpy(), lrep, W=W
    )
    sim_moe = nki.simulate(nki.jit(moe_ep_prefill))[2]
    o_base = sim_moe(
        bf(x), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]), dn_s.numpy(), nw.numpy(),
        ie, isrc, ni, dn_qb=qb, slot_w=sw, planes_bf16=True, x_exact=True,
        up_run=2048, dn_run=2048, nr_up=8, nr_dn=8, dq=0,
    )
    o_opt = sim_moe(
        bf(x), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]), dn_s.numpy(), nw.numpy(),
        ie, isrc, ni, dn_qb=qb, slot_w=sw, planes_bf16=True, x_exact=True,
    )
    b_bf = torch.from_numpy(np.asarray(o_base).view(np.uint16).astype(np.int32)).to(torch.int16).view(torch.bfloat16)
    o_bf = torch.from_numpy(np.asarray(o_opt).view(np.uint16).astype(np.int32)).to(torch.int16).view(torch.bfloat16)
    assert torch.equal(o_bf, b_bf)
    got = o_bf.view(2, T + 1, Hd)[:, :T].float().sum(0)
    if mode != "all_empty":
        ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
        assert ((got - ref).norm() / ref.norm()).item() < 1e-2
    else:
        assert (got == 0).all()

