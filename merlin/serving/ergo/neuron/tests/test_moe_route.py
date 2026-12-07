"""Router + work items + FP8 expert kernel (NKI simulator) + route_combine against the CPU MoE reference."""
from __future__ import annotations

import pytest
import torch

pytest.importorskip("nki")

from merlin.serving.ergo.neuron.ops import moe  # noqa: E402
from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2, run_sim  # noqa: E402


@pytest.mark.parametrize("Tb", [2, 4])
def test_routed_path_matches_reference(Tb):
    g = torch.Generator().manual_seed(Tb)
    T, Hd, I, E, k = 5, 2048, 512, 6, 3
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    gate = (torch.randn(Hd, E, generator=g) * 0.05).to(torch.bfloat16)
    bias = torch.randn(E, generator=g) * 0.1
    up, down = rand_fp8(g, E, Hd, I), rand_fp8(g, E, I, Hd)
    up_s, dn_s = rand_pow2(g, E, I, lo=-12, hi=-8), rand_pow2(g, E, Hd, lo=-10, hi=-6)
    norm_w = 1 + 0.1 * torch.randn(E, Hd, generator=g)
    w, ids = moe.router(x, gate, bias, k)
    wi = moe.work_items(ids, list(range(E)), Tb)
    W = wi["item_e"].shape[0] - 1
    xi = moe.gather_rows(x, wi["rows"], W).view(W, Tb, Hd)
    y = run_sim(xi, up, up_s, down, dn_s, wi["item_e"], wi["n_items"])  # [2, W, Tb, H]
    got = moe.route_combine(y.sum(0).reshape(W * Tb, Hd), wi["rows"], wi["route_k"], wi["item_e"],
                            int(wi["n_items"]), w, norm_w, T).to(torch.bfloat16)
    # reference routed part (shared expert zeroed)
    zero_sh = torch.zeros(Hd, 128, dtype=torch.bfloat16)
    ref = moe.moe_block_ref(x, gate, bias, up, up_s, down, dn_s, norm_w, zero_sh, zero_sh.t().contiguous(),
                            torch.ones(Hd), k)
    # the zero shared expert adds rmsnorm(0) = 0
    err = ((got.float() - ref.float()).norm() / ref.float().norm()).item()
    assert err < 1e-2, err  # kernel: fp32 z then one bf16 rounding; reference: bf16 z, bf16 relu2, bf16 y


@pytest.mark.parametrize("T,seed", [(1, 0), (7, 1), (32, 2)])
def test_ep_tables_dev_matches(T, seed):
    g = torch.Generator().manual_seed(seed)
    E, E_L = 64, 4
    ids = torch.stack([torch.randperm(E, generator=g)[:8] for _ in range(T)])
    local = torch.tensor([3, 17, 40, 63])
    if not bool((ids[0] == 17).any()):  # keep the routes of a token distinct
        ids[0, 0] = 17
    w = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
    RC = min(128, 4 * T)
    a = moe.ep_tables(ids, w, local, RC=RC)
    b = moe.ep_tables_dev(ids.to(torch.int32), w, local.to(torch.int32), RC=RC)
    for k in ("item_e", "item_dst_tok", "row_tok", "row_slot"):
        assert torch.equal(a[k].to(torch.int64), b[k].to(torch.int64)), k
    assert b["n_iter"].shape == (1, moe.NI_W) and bool((b["n_iter"] == int(a["n_iter"])).all())
    assert torch.equal(a["row_w"], b["row_w"])


@pytest.mark.parametrize("T", [8, 64])
def test_moe_decode_ep_rows_chunked_skewed(T, monkeypatch):
    """EP64 decode (4 experts per rank) with every row routed to the same experts: T * 4 local routes can exceed the
    kernel's 128 compact rows; moe_decode_ep chunks the rows so every call's tables fit (fake kernel: a per-expert
    linear map applied through the tables, compared with the direct sum over the routes)."""
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    E_L, H = 4, 16
    local = torch.arange(E_L) + 8
    calls = []

    def fake(xa, up, s2, dn, ds, nw, item_e, item_src, item_dst_tok, n_iter, row_tok, row_w, row_slot, **kw):
        Tc = xa.shape[0] - 1
        assert row_tok.shape[0] <= 128
        calls.append(row_tok.shape[0])
        out = torch.zeros(Tc, H)
        for c in range(row_tok.shape[0]):
            t = int(row_tok[c])
            if t < Tc:
                out[t] += float(row_w[c]) * xa[t].float() * (int(row_slot[c]) + 1)
        return out

    monkeypatch.setitem(MD._K, "ep_decode", (None, None, fake))
    g = torch.Generator().manual_seed(T)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    ids = torch.tensor([8, 9, 10, 11, 70, 71, 140, 200], dtype=torch.int32).repeat(T, 1)  # all 4 local, every row
    w = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
    L = dict(local=local, up=None, up_s2t=None, down=None, ds=None, nw=None)
    got = MD.moe_decode_ep(x, w, ids, L, tables="torch")
    ref = torch.zeros(T, H)
    for t in range(T):
        for k in range(8):
            e = int(ids[t, k])
            if 8 <= e < 12:
                ref[t] += w[t, k] * x[t].float() * (e - 8 + 1)
    assert torch.allclose(got, ref, atol=1e-5)
    assert len(calls) == -(-T // 32)


@pytest.mark.parametrize("I,qb", [(4096, True), (4096, False), (512, False)])
def test_kernel_layout_inverse_views(I, qb):
    """moe_layout's inverse views give back the canonical arrays bit-exactly (the torch path can run from the
    kernel-layout copy: one expert copy in HBM)."""
    from merlin.serving.ergo.neuron.ops import moe_layout as ML
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2
    g = torch.Generator().manual_seed(I)
    E, H = 3, 4096
    up, down = rand_fp8(g, E, H, I), rand_fp8(g, E, I, H)
    us, ds = rand_pow2(g, E, I, lo=-14, hi=-10), rand_pow2(g, E, H, lo=-12, hi=-8)
    ka = ML.kernel_args(up, us, down, ds, nprog=2, qblocked=qb)
    u8 = lambda t: t.view(torch.uint8) if t.dtype != torch.uint8 else t  # noqa: E731
    assert torch.equal(u8(ML.up_canonical(ka["up"], H)), u8(up))
    assert torch.equal(u8(ML.down_canonical(ka["down"], H, qb)), u8(down))
    assert torch.equal(ML.up_scale_canonical(ka["up_s2t"], I), us.float())


def test_prefill_tables_dev_dense_slot_w():
    """Dense-combine tables (owner None, det=False) == the host ep_prefill_tables incl. slot_w."""
    g = torch.Generator().manual_seed(3)
    T, E, E_L = 700, 256, 4
    ids = torch.argsort(torch.rand(T, E, generator=g), dim=1)[:, :8]
    ids[:300, :4] = torch.tensor([8, 9, 10, 11])
    w = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
    loc = torch.arange(8, 12)
    W = E_L + -(-T * 4 // 128)
    h = moe.ep_prefill_tables(ids, w, loc, W)
    d = moe.prefill_tables_dev(ids.to(torch.int32), w, None, None, None, loc, 2, 64, W, 0, det=False)
    for k in ("item_e", "item_src", "n_items"):
        assert torch.equal(d[k].to(h[k].dtype), h[k]), k
    assert torch.equal(d["slot_w"].reshape(-1), h["slot_w"])


@pytest.mark.parametrize("n_real", [1, 3, 4])
def test_prefill_items_equal_trip_counts(n_real):
    """Both table builders give every LNC program ceil(n / 2) items; an odd n's extra item is a pure pad item."""
    T, E_L = 300, 4
    ids = torch.full((T, 8), 200)
    loc = torch.arange(4)
    for e in range(n_real):  # n_real experts with 10 tokens each -> n_real items
        ids[e * 10:(e + 1) * 10, 0] = e
    w = torch.full((T, 8), 0.3)
    W = E_L + -(-T * 4 // 128) + 1
    h = moe.ep_prefill_tables(ids, w, loc, W)
    d = moe.prefill_tables_dev(ids.to(torch.int32), w, None, None, None, loc, 0, 64, W, 0, det=False)
    want = -(-n_real // 2)
    assert h["n_items"].view(-1).tolist() == [want, want]
    assert d["n_items"].view(-1).tolist() == [want, want]
    assert bool((h["item_src"][n_real:2 * want] == T).all())  # the extra item is all pads
    assert torch.equal(d["item_src"].to(h["item_src"].dtype), h["item_src"])


@pytest.mark.parametrize("T", [100, 512, 1000])
def test_hit_tokens_two_level(T):
    g = torch.Generator().manual_seed(T)
    m = (torch.rand(T, 4, generator=g) < torch.tensor([0.02, 0.3, 0.9, 0.0])).float()
    incl = torch.cumsum(m, 0)
    ref = (incl.t().unsqueeze(1) <= torch.arange(T, dtype=torch.float32).view(1, T, 1)).float().sum(2)
    got = moe._hit_tokens(incl, T)
    cnt = m.sum(0)
    for e in range(4):  # only j < count_e is defined (the rest are masked as pads)
        n = int(cnt[e])
        assert torch.equal(got[e, :n], ref[e, :n]), e


def test_consume_scratch_ignores_nonfinite_scratch():
    """moe_device.consume_scratch keeps scratch tensors live without letting uninitialised NaN / Inf values
    reach the result."""
    import torch
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    out = torch.randn(4, 8)
    for bad in (float("nan"), float("inf"), -float("inf"), 3e38):
        sc = torch.full((5, 8), bad)
        got = MD.consume_scratch((out, sc, torch.tensor([[bad]]), torch.ones(3, dtype=torch.int32),
                                  torch.full((2, 2), bad, dtype=torch.bfloat16)))
        assert torch.equal(got, out), bad


def test_gate_full_rebuilds_router_from_blocked_copy():
    """ERGO_MOE_ONE_COPY keeps no device copy of the torch router: moe_kl.gate_full rebuilds [H, E] from the
    kernel's blocked gate_b exactly (and passes a real [H, E] gate through)."""
    import torch
    from merlin.serving.ergo.neuron.engine.moe_kl import gate_full
    from merlin.serving.ergo.neuron.ops import moe
    g = torch.Generator().manual_seed(3)
    gate = torch.randn(1024, 256, generator=g).to(torch.bfloat16)
    L = dict(gate_b=moe.router_gate_blocked(gate), bias_r=moe.router_bias_rep(torch.zeros(256)))
    assert torch.equal(gate_full(torch.zeros(1, dtype=torch.bfloat16), L), gate)
    assert gate_full(gate, L) is gate
