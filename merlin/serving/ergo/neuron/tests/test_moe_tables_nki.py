"""`moe_tables_nki.ep_tables_kernel` (NKI simulator, LNC2) against `moe.ep_tables_dev`."""
import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")

from merlin.serving.ergo.neuron.ops import moe  # noqa: E402


def _rc(T, E_L):
    """The engine's RC: min(E_L, 8) * T, rounded up to a multiple of 128 past 128 (one-pass multi-tile kernel)."""
    rc = min(E_L, 8) * T
    return rc if rc <= 128 else -(-rc // 128) * 128


@pytest.mark.parametrize("T,E,E_L,seed,full", [(1, 256, 32, 0, 0), (8, 256, 32, 1, 0), (32, 256, 4, 2, 0),
                                               (5, 64, 8, 3, 0), (64, 256, 4, 4, 0), (128, 256, 4, 5, 0),
                                               (96, 256, 4, 6, 1), (128, 256, 4, 7, 1)])
def test_ep_tables_kernel_matches(T, E, E_L, seed, full):
    """full: every token routes to every local slot (RC rows all used; compact rows / offsets past 256 need the
    exact two-part bf16 matmul operands)."""
    from merlin.serving.ergo.neuron.ops.moe_tables_nki import ep_tables_kernel, local_rep

    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(E, generator=g)[:8] for _ in range(T)]).to(torch.int32)
    local = torch.arange(E_L, dtype=torch.int32) * (E // E_L) + 1
    ids[0, 0] = int(local[3])  # at least one local route
    if full:
        nonloc = torch.tensor(sorted(set(range(E)) - set(local.tolist())), dtype=torch.int32)
        ids = torch.stack([torch.cat([local[:8], nonloc[torch.randperm(len(nonloc), generator=g)[:8 - min(E_L, 8)]]])
                           for _ in range(T)])
    elif T >= 64:
        ids[::2, 0] = local[0]
        ids[1::3, 1] = local[2]
    w = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
    RC = _rc(T, E_L)
    ref = moe.ep_tables_dev(ids, w, local, RC=RC)
    got = nki.simulate(nki.jit(ep_tables_kernel))[2](ids.numpy(), w.numpy(), local_rep(local).numpy(), RC=RC)
    names = ("item_e", "item_src", "item_dst_tok", "n_iter", "row_tok", "row_w", "row_slot")
    for n, gv in zip(names, got):
        gv = torch.from_numpy(np.asarray(gv))
        assert tuple(gv.shape) == tuple(ref[n].shape), (n, gv.shape, ref[n].shape)
        assert torch.equal(gv.to(ref[n].dtype), ref[n]), (n, gv.view(-1)[:20], ref[n].view(-1)[:20])



@pytest.mark.parametrize("T,E_L", [(1, 32), (8, 32), (64, 4), (128, 4)])
def test_router_fused_tables_matches(T, E_L):
    """ergo_router(local_rep=, RC=) builds the tables from its own routing = ep_tables_dev of the router's output."""
    import ml_dtypes

    from merlin.serving.ergo.neuron.ops.moe_router_nki import ergo_router
    from merlin.serving.ergo.neuron.ops.moe_tables_nki import local_rep

    g = torch.Generator().manual_seed(7 + T)
    x = torch.randn(T, moe.H, generator=g).to(torch.bfloat16)
    gate = (torch.randn(moe.H, moe.E, generator=g) * 0.02).to(torch.bfloat16)
    bias = torch.randn(moe.E, generator=g) * 0.05
    local = torch.arange(E_L, dtype=torch.int32) * (moe.E // E_L)
    bias[local[:3].long()] += 0.6  # some local routes
    RC = _rc(T, E_L)
    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    args = (bf(x), bf(moe.router_gate_blocked(gate)), moe.router_bias_rep(bias).numpy())
    w8, ids = nki.simulate(nki.jit(ergo_router))[2](*args)
    ref = moe.ep_tables_dev(torch.from_numpy(np.asarray(ids).astype(np.int32)),
                            torch.from_numpy(np.asarray(w8, dtype=np.float32)), local, RC=RC)
    got = nki.simulate(nki.jit(ergo_router))[2](*args, local_rep=local_rep(local).numpy(), RC=RC)
    names = ("item_e", "item_src", "item_dst_tok", "n_iter", "row_tok", "row_w", "row_slot")
    assert len(got) == len(names)
    for n, gv in zip(names, got):
        gv = torch.from_numpy(np.asarray(gv))
        assert torch.equal(gv.to(ref[n].dtype), ref[n]), (n, gv.view(-1)[:16], ref[n].view(-1)[:16])
    assert int(ref["n_iter"][0, 0]) >= 1


def test_ep_tables_kernel_rmask():
    """Padding rows (rmask 0) route nowhere: = ep_tables_dev with their ids replaced by -1."""
    from merlin.serving.ergo.neuron.ops.moe_tables_nki import ep_tables_kernel, local_rep

    g = torch.Generator().manual_seed(11)
    T, E, E_L = 8, 256, 32
    ids = torch.stack([torch.randperm(E, generator=g)[:8] for _ in range(T)]).to(torch.int32)
    local = torch.arange(E_L, dtype=torch.int32)
    ids[:, 0] = torch.arange(T, dtype=torch.int32)  # every row has a local route
    w = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
    rm = torch.tensor([1, 1, 0, 1, 0, 0, 0, 0], dtype=torch.float32).view(T, 1)
    RC = min(128, min(E_L, 8) * T)
    ref = moe.ep_tables_dev(torch.where(rm > 0, ids, torch.full_like(ids, -1)), w, local, RC=RC)
    got = nki.simulate(nki.jit(ep_tables_kernel))[2](ids.numpy(), w.numpy(), local_rep(local).numpy(), RC=RC,
                                                      rmask=rm.numpy())
    names = ("item_e", "item_src", "item_dst_tok", "n_iter", "row_tok", "row_w", "row_slot")
    for n, gv in zip(names, got):
        gv = torch.from_numpy(np.asarray(gv))
        assert torch.equal(gv.to(ref[n].dtype), ref[n]), n
