"""6-bit per-channel E4M1 expert weight packing & NKI kernel parity (`ops/moe_e4m1.py`, adapted from #73)."""

from __future__ import annotations

import pytest
import torch

from merlin.serving.ergo.neuron.ops import moe_e4m1 as M


def test_round_is_identity_on_e4m1_and_rne_elsewhere():
    b = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    q = M.round_e4m1_u8(b)
    assert ((q.to(torch.int32) & 3) == 0).all()
    e4 = (b.to(torch.int32) & 3) == 0
    mag = b.to(torch.int32) & 0x7F
    keep = e4 & (mag <= M.CAP)
    assert torch.equal(q[keep], b[keep])                      # already E4M1: unchanged
    assert int((q.to(torch.int32) & 0x7F).max()) <= M.CAP     # capped at 192.0 (0x74), never +Inf code 0x78
    # Round-to-nearest-even (ties to even multiple of 4):
    for src, want in ((0x01, 0x00), (0x02, 0x00), (0x03, 0x04), (0x06, 0x08), (0x05, 0x04), (0x86, 0x88)):
        assert int(M.round_e4m1_u8(torch.tensor([src], dtype=torch.uint8))) == want, hex(src)


def test_pack_unpack_roundtrip_and_size():
    g = torch.Generator().manual_seed(3)
    u8 = M.round_e4m1_u8(torch.randint(0, 256, (3, 5 * M.ROW), generator=g, dtype=torch.int32).to(torch.uint8))
    pk = M.pack_rows(u8)
    assert pk.dtype == torch.int32 and tuple(pk.shape) == (3, 5 * M.PWPR)
    assert pk.numel() * 4 * 4 == u8.numel() * 3               # 6 bits per weight
    assert torch.equal(M.unpack_rows(pk), u8)


def test_e4m1_weight_exact_on_fp8_row_kn_like_values():
    """E2M1 * 2^(5 - d) bytes with d <= 11 are already E4M1 (0 bytes rounded); d=12 rounds cleanly."""
    fp4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    g = torch.Generator().manual_seed(5)
    v = (fp4[torch.randint(0, 8, (2, 4 * M.ROW), generator=g)]
         * torch.where(torch.rand(2, 4 * M.ROW, generator=g) < 0.5, -1.0, 1.0))
    d = torch.randint(0, 12, (2, 4 * M.ROW // 32), generator=g).repeat_interleave(32, 1)
    w = (v * torch.exp2(5.0 - d.float())).to(torch.float8_e4m3fn)
    pk, q, nrnd = M.e4m1_weight(w)
    assert nrnd == 0 and torch.equal(q.view(torch.uint8), w.view(torch.uint8))
    assert torch.equal(M.unpack_rows(pk), w.view(torch.uint8))
    w12 = (torch.tensor([[0.5]]).expand(1, M.ROW) * 2.0 ** (5 - 12)).to(torch.float8_e4m3fn)
    _, q12, n12 = M.e4m1_weight(w12)
    assert n12 == M.ROW and float(q12.float().abs().max()) in (0.0, 2.0 ** -7)


def test_packed_detection_and_torch_refusal():
    from merlin.serving.ergo.neuron.engine import moe_kl

    assert M.kw(dict(up=torch.zeros(2, 3, dtype=torch.float8_e4m3fn))) == {}
    assert M.kw(dict(up=torch.zeros(2, 384, dtype=torch.int32))) == dict(e4m1=2)
    assert M.kw(dict(e4m1=True)) == dict(e4m1=2) and M.packed(dict(e4m1=True))
    with pytest.raises(NotImplementedError, match="ERGO_MOE_E4M1_6BIT"):
        moe_kl.kl_experts(dict(up=torch.zeros(2, 384, dtype=torch.int32), e4m1=True), 2048)


@pytest.mark.parametrize("T,ctile,mode", [(32, 2, 1), (16, 1, 1), (128, 1, 1), (32, 2, 2)])
def test_decode_e4m1_bitwise_vs_fp8_sim(T, ctile, mode):
    """moe_ep_decode(e4m1=1|2) on packed rows == moe_ep_decode on E4M1-rounded FP8 weights, bit-exact."""
    import numpy as np
    nki = pytest.importorskip("nki")
    import ml_dtypes
    from merlin.serving.ergo.neuron.ops import moe, moe_layout
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2

    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    f8 = lambda t: t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3)  # noqa: E731
    g = torch.Generator().manual_seed(7)
    Hd, I, E, E_L, k = 2048, 4096, 16, 4, 8
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    local = torch.tensor([1, 5, 9, 13])
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-13, hi=-9), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, qblocked=True)
    upk, upq, _ = M.e4m1_weight(ka["up"])
    dnk, dnq, _ = M.e4m1_weight(ka["down"])
    RC = max(128, -(-min(E_L, 8) * T // 128) * 128)
    tb = moe.ep_tables_dev(ids.to(torch.int32), w, local.to(torch.int32), RC=RC)
    tabs = [tb[n_].numpy() for n_ in ("item_e", "item_src", "item_dst_tok", "n_iter", "row_tok", "row_w", "row_slot")]
    kw = dict(allrows=True, x_pad=False, up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4, ctile=ctile)
    ref = nki.simulate(nki.jit(moe_ep_decode))[2](
        bf(x), f8(upq), ka["up_s2t"].numpy(), f8(dnq), dn_s.numpy(), nw.numpy(), *tabs, **kw,
    )
    got = nki.simulate(nki.jit(moe_ep_decode))[2](
        bf(x), upk.numpy(), ka["up_s2t"].numpy(), dnk.numpy(), dn_s.numpy(), nw.numpy(), *tabs, e4m1=mode, **kw,
    )
    r = torch.from_numpy(np.asarray(ref[0] if isinstance(ref, (tuple, list)) else ref, dtype=np.float32))
    o = torch.from_numpy(np.asarray(got[0] if isinstance(got, (tuple, list)) else got, dtype=np.float32))
    assert r.abs().sum() > 0
    assert torch.equal(o, r), float((o - r).abs().max())


@pytest.mark.parametrize("fepi,qb,mode,xkw", [(True, True, 1, {}), (True, True, 2, {}), (False, False, 2, {}),
                                              (True, True, 2, dict(pipe=True)), (True, True, 1, dict(pipe=True))])
def test_prefill_e4m1_bitwise_vs_fp8_sim(fepi, qb, mode, xkw):
    """moe_ep_prefill(e4m1=1|2) on packed rows == moe_ep_prefill on E4M1-rounded FP8 weights, bit-exact (also with
    the pipelined item loop)."""
    import numpy as np
    nki = pytest.importorskip("nki")
    import ml_dtypes
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
    from merlin.serving.ergo.neuron.ops import moe_layout
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import moe_ep_prefill
    from merlin.serving.ergo.neuron.ops.moe_prefill_tables_nki import prefill_tables_kernel
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2

    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    f8 = lambda t: t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3)  # noqa: E731
    g = torch.Generator().manual_seed(11)
    T, Hd, I, E, E_L, k = 160, 2048, 4096, 16, 4, 8
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    local = torch.tensor([1, 4, 6, 11])
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    ids[:80, :2] = torch.tensor([1, 6])
    w = (torch.rand(T, k, generator=g) + 0.2).to(torch.bfloat16).float()
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-13, hi=-9), rand_pow2(g, E_L, Hd, lo=-10, hi=-6)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nprog=2, qblocked=qb)
    upk, upq, _ = M.e4m1_weight(ka["up"])
    dnk, dnq, _ = M.e4m1_weight(ka["down"])
    W, _ = prefill_capacity_static(T, E_L, 1, 1, K=k)
    lrep = local.float().view(1, E_L).expand(128, E_L).contiguous().numpy()
    ie, isrc, ni, sw = nki.simulate(nki.jit(prefill_tables_kernel))[2](
        ids.to(torch.int32).numpy(), w.numpy(), lrep, W=W, balance=True,
    )
    sim = nki.simulate(nki.jit(moe_ep_prefill))[2]
    kw = dict(dn_qb=qb, slot_w=sw, planes_bf16=True, x_exact=True, fepi=fepi, up_run=8192, dn_run=8192, dq=1)
    o_ref = sim(bf(x), f8(upq), ka["up_s2t"].numpy(), f8(dnq), dn_s.numpy(), nw.numpy(), ie, isrc, ni, **kw)
    o_e4 = sim(bf(x), upk.numpy(), ka["up_s2t"].numpy(), dnk.numpy(), dn_s.numpy(), nw.numpy(), ie, isrc, ni,
               e4m1=mode, **kw, **xkw)
    r = np.asarray(o_ref).view(np.uint16).reshape(2, T + 1, Hd)[:, :T]
    o = np.asarray(o_e4).view(np.uint16).reshape(2, T + 1, Hd)[:, :T]
    assert np.abs(r.astype(np.int32)).sum() > 0
    assert np.array_equal(o, r), int((o != r).sum())


def test_layer_weights_e4m1_decode_plumbing(monkeypatch):
    """Both load-time E4M1 packing and the pre-packed `e4m1_packed` hook match FP8 bit-exact in moe_decode_ep."""
    pytest.importorskip("nki")
    for k_, v_ in dict(NEURON_PLATFORM_TARGET_OVERRIDE="trn2", NEURON_LIBTORCH_CPU_MODE="1", NKI_SIMULATOR="1").items():
        monkeypatch.setenv(k_, v_)
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2

    g = torch.Generator().manual_seed(9)
    T, Hd, I, E, E_L = 32, 2048, 4096, 16, 4
    rnd = lambda t: M.round_e4m1_u8(t.view(torch.uint8)).view(torch.float8_e4m3fn)  # noqa: E731
    up, down = rnd(rand_fp8(g, E, Hd, I)), rnd(rand_fp8(g, E, I, Hd))
    up_s, dn_s = rand_pow2(g, E, I, lo=-13, hi=-9), rand_pow2(g, E, Hd, lo=-10, hi=-6)
    en = 1 + 0.1 * torch.randn(E, Hd, generator=g)
    gate, bias = torch.zeros(Hd, E, dtype=torch.bfloat16), torch.zeros(E)
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:8] for _ in range(T)])
    w = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
    loc = [4, 5, 6, 7]
    outs, Ls = [], []
    for on in (False, True):
        monkeypatch.setattr(M, "ENABLED", on)
        L = MD.ep_layer_weights(up, up_s, down, dn_s, en, gate, bias, loc)
        assert bool(L.get("e4m1")) == on and L["lr"]
        if on:
            assert L["up"].dtype == torch.int32 and L["up"].numel() * 4 * 4 == Hd * I * E_L * 3
            assert L["e4m1_rounded"] == 0
        Ls.append(L)
        outs.append(MD.moe_decode_ep(x, w, ids, L, tables="torch", one_pass=True, ctile=2))
    assert outs[0].abs().sum() > 0
    assert torch.equal(outs[0], outs[1])
    # Pre-packed shards hook (with env off) reproduces the exact load-time packed dict.
    monkeypatch.setattr(M, "ENABLED", False)
    pk = (M.e4m1_weight(Ls[0]["up"])[0], M.e4m1_weight(Ls[0]["down"])[0], 7)
    Lp = MD.ep_layer_weights(None, up_s, None, dn_s, en, gate, bias, loc, e4m1_packed=pk)
    assert Lp["e4m1"] and Lp["e4m1_rounded"] == 7 and Lp["lr"] and set(Lp) == set(Ls[1])
    for k_, v_ in Ls[1].items():
        if isinstance(v_, torch.Tensor):
            assert torch.equal(Lp[k_], v_), k_
    assert M.kw(Lp) == dict(e4m1=2)
