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


def _dense_planes(x, ids, w, local, ka, dn_s, nw, W, det, pb=True, bal=False, fepi=True):
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import moe_ep_prefill
    T, Hd = x.shape
    tb = (
        moe.prefill_tables_det_balanced(ids, w, local, W)
        if bal
        else moe.prefill_tables_dev(ids, w, None, None, None, local, 0, 1, W, 0, det=det)
    )
    o = nki.simulate(nki.jit(moe_ep_prefill))[2](bf(x), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]),
                                                  dn_s.numpy(), nw.numpy(), tb["item_e"].numpy(),
                                                  tb["item_src"].numpy(), tb["n_items"].numpy(),
                                                  slot_w=tb["slot_w"].numpy(), planes_bf16=pb, x_exact=True,
                                                  fepi=fepi)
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


@pytest.mark.parametrize(
    "E_L,mode,qb,Hd,I",
    [
        (4, "skew", True, 4096, 1024),
        (3, "skew", False, 2048, 256),
        (4, "empty_odd", True, 2048, 256),
        (4, "all_empty", True, 2048, 256),
    ],
)
def test_moe_ep_prefill_opt_bitwise_sim(E_L, mode, qb, Hd, I):
    """Optimized 8 KiB HWDGE + NKI tables path is bitwise identical to baseline 2 KiB path on valid rows [:T]."""
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import moe_ep_prefill
    from merlin.serving.ergo.neuron.ops.moe_prefill_tables_nki import prefill_tables_kernel

    g = torch.Generator().manual_seed(31)
    T, E, k = 160, 16, 4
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
    b_valid = b_bf.view(2, T + 1, Hd)[:, :T]
    o_valid = o_bf.view(2, T + 1, Hd)[:, :T]
    assert torch.equal(o_valid, b_valid)
    got = o_valid.float().sum(0)
    if mode != "all_empty":
        ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
        assert ((got - ref).norm() / ref.norm()).item() < 1e-2
    else:
        assert (got == 0).all()


def _skewed(g, T, E, k, hot, frac):
    """T rows routed top-k over E experts, with fraction `frac` forced onto `hot`."""
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    nh = int(frac * T)
    for t in range(nh):
        if hot not in ids[t].tolist():
            ids[t, 0] = hot
    return ids


@pytest.mark.parametrize("T,frac,E_L", [(1024, 0.9, 4), (1500, 0.6, 4), (300, 0.0, 4), (1024, 0.8, 3)])
def test_prefill_det_balanced_tables(T, frac, E_L):
    """Balanced det tables: exact same route multiset, trip count never higher and drops for a hot slot."""
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
    g = torch.Generator().manual_seed(31)
    E, k = 64, 4
    local = torch.tensor([1, 4, 6, 7][:E_L])
    ids = _skewed(g, T, E, k, 1, frac)
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    W, _ = prefill_capacity_static(T, E_L, 1, 1, K=k)
    a = moe.prefill_tables_dev(ids, w, None, None, None, local, 0, 1, W, 0, det=True)
    b = moe.prefill_tables_det_balanced(ids, w, local, W)
    na, nb = int(a["n_items"][0]), int(b["n_items"][0])
    assert nb <= na, (nb, na)
    if frac >= 0.6:
        assert nb < na, (nb, na)

    def routes(tb):
        src, e, sw = tb["item_src"], tb["item_e"].view(-1, 1).expand_as(tb["item_src"]), tb["slot_w"]
        n = int(tb["n_items"][0])
        rows = torch.cat([torch.arange(p_, 2 * n, 2) for p_ in (0, 1)])
        rows = rows[rows < src.shape[0]]
        keep = src[rows] < T
        return sorted(zip(src[rows][keep].tolist(), e[rows][keep].tolist(), sw[rows][keep].tolist()))

    ra, rb = routes(a), routes(b)
    assert ra == rb and len(set((t, e) for t, e, _ in rb)) == len(rb)
    if nb == na and frac == 0.0:
        for k_ in ("item_e", "item_src", "n_items", "slot_w"):
            assert torch.equal(a[k_], b[k_]), k_


@pytest.mark.parametrize("pb", [True, False])
def test_prefill_det_balanced_bitwise_sim(pb):
    """Balanced det tables cut trip count on a hot slot and produce BITWISE identical routed partial."""
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
    g = torch.Generator().manual_seed(37)
    T, Hd, I, E, E_L, k = 1024, 2048, 256, 64, 4, 4
    local = torch.tensor([1, 4, 6, 7])
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-12, hi=-8), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nprog=2)
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = _skewed(g, T, E, k, 1, 0.9)
    ids[: T // 3, 1] = 6
    ids[:, 2] = torch.where(ids[:, 2] == 6, torch.full_like(ids[:, 2], 9), ids[:, 2])
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    W, _ = prefill_capacity_static(T, E_L, 1, 1, K=k)
    got_a, ta = _dense_planes(x, ids, w, local, ka, dn_s, nw, W, det=True, pb=pb, bal=False)
    got_b, tb = _dense_planes(x, ids, w, local, ka, dn_s, nw, W, det=True, pb=pb, bal=True)
    assert int(tb["n_items"][0]) < int(ta["n_items"][0]), (tb["n_items"], ta["n_items"])
    assert torch.equal(got_a, got_b), (got_a - got_b).abs().max()
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    assert ((got_b - ref).norm() / ref.norm()).item() < 1e-2


@pytest.mark.parametrize("pb,E_L", [(True, 4), (False, 4), (True, 3)])
def test_prefill_fepi_bitwise_sim(pb, E_L):
    """FEPI (faster per-item epilogue) produces BITWISE identical planes to the original epilogue."""
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
    g = torch.Generator().manual_seed(41)
    T, Hd, I, E, k = 300, 2048, 256, 16, 4
    local = torch.tensor([1, 4, 6, 7][:E_L])
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-12, hi=-8), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nprog=2)
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    W, _ = prefill_capacity_static(T, E_L, 1, 1, K=k)
    a, _ = _dense_planes(x, ids, w, local, ka, dn_s, nw, W, det=True, pb=pb, fepi=False)
    b, _ = _dense_planes(x, ids, w, local, ka, dn_s, nw, W, det=True, pb=pb, fepi=True)
    assert torch.equal(a, b), (a - b).abs().max()
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    assert ((b - ref).norm() / ref.norm()).item() < 1e-2


def test_prefill_routed_bf16_bitwise_sim():
    """Summing the two bf16 prefill planes directly in bf16 is bitwise equal to fp32 sum rounded to bf16."""
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import moe_ep_prefill
    g = torch.Generator().manual_seed(43)
    T, Hd, I, E, E_L, k = 160, 2048, 256, 16, 4, 4
    local = torch.tensor([1, 4, 6, 7])
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-12, hi=-8), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nprog=2)
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    W, _ = prefill_capacity_static(T, E_L, 1, 1, K=k)
    tb = moe.prefill_tables_det_balanced(ids, w, local, W)
    out = nki.simulate(nki.jit(moe_ep_prefill))[2](
        bf(x), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]), dn_s.numpy(), nw.numpy(),
        tb["item_e"].numpy(), tb["item_src"].numpy(), tb["n_items"].numpy(),
        slot_w=tb["slot_w"].numpy(), planes_bf16=True, x_exact=True, fepi=True,
    )
    pv = torch.from_numpy(np.asarray(out).view(np.uint16).astype(np.int32)).to(torch.int16).view(torch.bfloat16)
    pv = pv.view(2, T + 1, Hd)
    got_bf16 = pv[0, :T] + pv[1, :T]
    ref_bf16 = (pv[0, :T].float() + pv[1, :T].float()).to(torch.bfloat16)
    assert torch.equal(got_bf16, ref_bf16), (got_bf16.float() - ref_bf16.float()).abs().max()


def _bal_case(case):
    """Routing cases for in-kernel BALANCE tables: (T, E_L, ids, w) over 64 experts, local slots [1, 4, 6, 7][:E_L]."""
    g = torch.Generator().manual_seed(41)
    E, k = 64, 8
    spec = {"hot90": (1024, 4), "hot60": (1500, 4), "nogain": (300, 4), "odd3": (1024, 3), "two": (512, 2),
            "tie": (603, 4), "empty": (400, 4), "sp4096": (4096, 4), "one": (260, 1)}
    T, E_L = spec[case]
    local = [1, 4, 6, 7][:E_L]
    nonloc = torch.tensor([e for e in range(E) if e not in (1, 4, 6, 7)])
    if case in ("tie", "empty"):  # only non-local routes; (tie) half the rows to slot 0 (id 1), half to slot 2 (id 6)
        ids = torch.stack([nonloc[torch.randperm(len(nonloc), generator=g)[:k]] for _ in range(T)])
        if case == "tie":  # two hottest slots, both on program 0 (the swap is taken)
            ids[:300, 0] = 1
            ids[300:600, 0] = 6  # (rows 600..602: the pad rows below)
            ids[::7, 1] = 4  # a cooler odd slot shared by both halves
    else:
        frac = {"hot90": 0.9, "hot60": 0.6, "nogain": 0.0, "odd3": 0.8, "two": 0.95, "sp4096": 0.55, "one": 0.7}[case]
        ids = _skewed(g, T, E, k, 1, frac)
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    ids[-3:] = -1
    w[-3:] = 0.0
    return T, torch.tensor(local), ids, w


@pytest.mark.parametrize("case", ["hot90", "hot60", "nogain", "odd3", "two", "tie", "empty", "one", "sp4096"])
def test_prefill_tables_nki_balance_kernel_bitwise_sim(case):
    """prefill_tables_kernel(balance=True): BALANCE inside the kernel (q(t), swap decision, per-program subsets,
    paired scatter) matches prefill_tables_det_balanced bitwise with no torch prelude: hot slot > 50% (swap taken),
    no gain (swap not taken: det tables), tied hottest slots, empty rank, odd / one / two local slots, SP chunk T=4096.
    """
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
    from merlin.serving.ergo.neuron.ops.moe_prefill_tables_nki import prefill_tables_kernel

    T, local, ids, w = _bal_case(case)
    E_L = local.shape[0]
    W, _ = prefill_capacity_static(T, E_L, 1, 1, K=ids.shape[1])
    ref = moe.prefill_tables_det_balanced(ids, w, local, W)
    det = moe.prefill_tables_dev(ids, w, None, None, None, local, 0, 1, W, 0, det=True)
    swapped = not torch.equal(ref["item_src"], det["item_src"])
    # (two: a hot slot over 90% whose parity split does not shorten the longer program - swap not taken)
    assert swapped == (case not in ("nogain", "empty", "two")), (case, swapped)
    lrep = local.float().view(1, E_L).expand(128, E_L).contiguous().numpy()
    out = nki.simulate(nki.jit(prefill_tables_kernel))[2](
        ids.to(torch.int32).numpy(), w.numpy(), lrep, W=W, balance=True,
    )
    ie, isrc, ni, sw = [torch.from_numpy(np.asarray(x)) for x in out]
    assert torch.equal(ni, ref["n_items"]), (ni.view(-1).tolist(), ref["n_items"].view(-1).tolist())
    assert torch.equal(ie, ref["item_e"]), (ie != ref["item_e"]).nonzero()[:8].tolist()
    assert torch.equal(isrc, ref["item_src"]), (isrc != ref["item_src"]).nonzero()[:8].tolist()
    assert torch.equal(sw, ref["slot_w"])
    if case == "hot90":  # (unbalanced kernel on the same rows: det tables unchanged)
        out = nki.simulate(nki.jit(prefill_tables_kernel))[2](ids.to(torch.int32).numpy(), w.numpy(), lrep, W=W)
        assert all(
            torch.equal(torch.from_numpy(np.asarray(x)), det[k_])
            for x, k_ in zip(out, ("item_e", "item_src", "n_items", "slot_w"))
        )


@pytest.mark.parametrize("G,frac,E_L", [(2, 0.9, 4), (4, 0.9, 4), (4, 0.3, 3), (2, 0.0, 4)])
def test_prefill_group_tables(G, frac, E_L):
    """#45 weight-stationary schedule: same route multiset per program, every group one expert, equal tier counts on
    both programs, the slot count per program unchanged (fits W)."""
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import group_tiers
    g = torch.Generator().manual_seed(43)
    T, E, k = 1500, 64, 4
    local = torch.tensor([1, 4, 6, 7][:E_L])
    ids = _skewed(g, T, E, k, 1, frac)
    ids[-5:] = -1
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    w[-5:] = 0.0
    W, _ = prefill_capacity_static(T, E_L, 1, 1, K=k)
    a = moe.prefill_tables_det_balanced(ids, w, local, W)
    b = moe.prefill_group_tables(a["item_e"], a["item_src"], a["slot_w"], a["n_items"], G, T)
    tiers = group_tiers(G)
    assert b["n_items"].shape == (2, len(tiers)) and torch.equal(b["n_items"][0], b["n_items"][1])
    n_rows = sum(int(c) * s for c, s in zip(b["n_items"][0], tiers))
    assert n_rows == int(a["n_items"][0])
    for p_ in range(2):
        def items(tb, n):
            rows = [p_ + 2 * j for j in range(n)]
            return sorted((int(tb["item_e"][r]), tuple(tb["item_src"][r].tolist()), tuple(tb["slot_w"][r].tolist()))
                          for r in rows if bool((tb["item_src"][r] < T).any()))
        assert items(a, int(a["n_items"][p_])) == items(b, n_rows)
        j = 0
        for c, s in zip(b["n_items"][0].tolist(), tiers):
            for _ in range(c):
                es = {int(b["item_e"][p_ + 2 * (j + i)]) for i in range(s)}
                assert len(es) == 1, (s, es)
                j += s
    if frac >= 0.9:
        assert int(b["n_items"][0][0]) >= 1  # the hot expert forms full groups


@pytest.mark.parametrize("G,fp8x", [(2, False), (4, False), (4, True)])
def test_prefill_wsg_sim(G, fp8x):
    """#45 weight-stationary group path (opt-in gsz / fp8x) vs the served kernel on the same balanced tables: BF16
    matches up to the bf16-plane accumulation order (items reorder into tiers; the per-item math is bitwise),
    FP8xFP8 double_row is within the E4M3 activation error (~4% rel_l2 here, see KNOWN_DEAD_ENDS.md)."""
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import moe_ep_prefill
    g = torch.Generator().manual_seed(47)
    T, Hd, I, E, E_L, k = 1100, 2048, 512, 16, 4, 4
    local = torch.tensor([1, 4, 6, 7])
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-12, hi=-8), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nprog=2, qblocked=True)
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = _skewed(g, T, E, k, 1, 0.9)
    ids[-4:] = -1
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    w[-4:] = 0.0
    W, _ = prefill_capacity_static(T, E_L, 1, 1, K=k)
    a = moe.prefill_tables_det_balanced(ids, w, local, W)

    def run(tb, **kw):
        o = nki.simulate(nki.jit(moe_ep_prefill))[2](bf(x), f8(ka["up"]), ka["up_s2t"].numpy(), f8(ka["down"]),
                                                      dn_s.numpy(), nw.numpy(), tb["item_e"].numpy(),
                                                      tb["item_src"].numpy(), tb["n_items"].numpy(),
                                                      slot_w=tb["slot_w"].numpy(), planes_bf16=True, x_exact=True,
                                                      fepi=True, dn_qb=True, **kw)
        o = torch.from_numpy(np.asarray(o).view(np.uint16).astype(np.int32)).to(torch.int16).view(torch.bfloat16)
        o = o.float().view(2, T + 1, Hd)
        return o[0, :T] + o[1, :T]

    base = run(a)
    b = moe.prefill_group_tables(a["item_e"], a["item_src"], a["slot_w"], a["n_items"], G, T)
    assert int(b["n_items"][0][0]) >= 1, b["n_items"]  # at least one full G group per program
    got = run(b, gsz=G, fp8x=fp8x)
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    rel_base = ((got - base).norm() / base.norm()).item()
    rel_ref = ((got - ref).norm() / ref.norm()).item()
    if fp8x:
        assert 1e-2 < rel_ref < 6e-2, rel_ref
    else:
        assert rel_base < 1e-3 and rel_ref < 5e-3, (rel_base, rel_ref)



