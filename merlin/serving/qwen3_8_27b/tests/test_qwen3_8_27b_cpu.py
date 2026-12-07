"""Weightless Tier-1 CPU unit tests for Qwen3.8-27B math and NKI CPU emulations (no Neuron SDK required)."""

from __future__ import annotations

import torch

from merlin.serving.qwen3_8_27b import layers as L
from merlin.serving.qwen3_8_27b import nki_attn, nki_gdn, nki_gemm


def test_gdn_chunk_rule_matches_recurrent_ref():
    g = torch.Generator().manual_seed(0)
    T, HV, D = 16, 4, 16
    q = L.l2norm(torch.randn(HV, T, D, generator=g))
    k = L.l2norm(torch.randn(HV, T, D, generator=g))
    v = torch.randn(HV, T, D, generator=g)
    decay = -torch.rand(HV, T, generator=g) * 1.5
    beta = torch.sigmoid(torch.randn(HV, T, generator=g))
    s0 = torch.randn(HV, D, D, generator=g) * 0.1

    out_chunk, s_chunk = L.gdn_chunk_rule(q, k, v, decay, beta, s0, chunk=8)

    s_ref = s0.unsqueeze(0).clone()
    outs = []
    for t in range(T):
        o_t, s_ref = L.gdn_recurrent_step_ref(
            q[:, t].unsqueeze(0),
            k[:, t].unsqueeze(0),
            v[:, t].unsqueeze(0),
            decay[:, t].unsqueeze(0),
            beta[:, t].unsqueeze(0),
            s_ref,
        )
        outs.append(o_t.squeeze(0))
    out_ref = torch.stack(outs, dim=1)

    assert torch.allclose(out_chunk, out_ref, atol=1e-4, rtol=1e-3)
    assert torch.allclose(s_chunk, s_ref.squeeze(0), atol=1e-4, rtol=1e-3)


def test_gdn_nkired_cpu_emulation_matches_torch_red():
    g = torch.Generator().manual_seed(1)
    B, HK, HV, DK = 2, 2, 4, 128
    conv_dim = 2 * HK * DK + HV * DK
    a_neg = -torch.rand(HV, generator=g) * 3.0
    dt_bias = torch.randn(HV, generator=g) * 0.3
    norm_w = (1.0 + 0.1 * torch.randn(DK, generator=g)).to(torch.bfloat16)

    s_nki = torch.randn(B, HV, DK, DK, generator=g) * 0.1
    s_ref = s_nki.clone()
    ptr = s_nki.data_ptr()

    for _ in range(4):
        conv_out = (torch.randn(B, conv_dim, generator=g) * 0.5).to(torch.bfloat16)
        b_in = torch.randn(B, HV, generator=g).to(torch.bfloat16)
        a_in = torch.randn(B, HV, generator=g).to(torch.bfloat16)
        z = torch.randn(B, HV, DK, generator=g).to(torch.bfloat16)

        q, k, v, decay, beta = L.gdn_qkvgb(conv_out, b_in, a_in, a_neg, dt_bias, HK, HV)
        o_ref, s_ref = L.gdn_recurrent_step(q, k, v, decay, beta, s_ref, mode="red")
        y_ref = L.gated_rmsnorm(o_ref, z, norm_w)

        o_nki, rstd = nki_gdn.gdn_decode_nkired(conv_out, b_in, a_in, a_neg, dt_bias, HK, HV, s_nki, qk="fold")
        y_nki = L.gated_rmsnorm_rstd(o_nki, rstd, z, norm_w)

        assert s_nki.data_ptr() == ptr  # updated in place
        assert torch.allclose(o_nki, o_ref, atol=1e-4, rtol=1e-3)
        assert torch.allclose(s_nki, s_ref, atol=1e-4, rtol=1e-3)
        assert torch.allclose(y_nki.float(), y_ref.float(), atol=2e-2, rtol=2e-2)


def test_nki_attn_decode_cpu_emulation():
    g = torch.Generator().manual_seed(2)
    B, NQ, HD, ctx = 2, 6, 128, 128
    nki_attn.prepare([ctx], NQ, HD)
    q = (torch.randn(B, NQ, HD, generator=g) * 0.2).to(torch.bfloat16)
    kc = (torch.randn(B + 1, ctx, HD, generator=g) * 0.2).to(torch.bfloat16)
    vc = (torch.randn(B + 1, ctx, HD, generator=g) * 0.2).to(torch.bfloat16)
    pos = torch.tensor([10, 63], dtype=torch.int32)

    out = nki_attn.attn_decode_nki(q, kc, vc, pos, ctx)
    assert out.shape == (B, NQ * HD)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()


def test_nki_prefill_mm_cpu_emulation():
    g = torch.Generator().manual_seed(3)
    x = torch.randn(128, 256, generator=g).to(torch.bfloat16)
    w = torch.randn(256, 256, generator=g).to(torch.bfloat16)
    full = nki_gemm.prefill_mm(x, w)
    half = nki_gemm.prefill_mm(x, w, n0=64, n=128)
    ref = (x.float() @ w.float()).to(torch.bfloat16)
    assert torch.equal(full, ref)
    assert torch.equal(half, ref[:, 64:192])


def test_rope_and_rmsnorm():
    g = torch.Generator().manual_seed(4)
    x = torch.randn(2, 8, 4, 64, generator=g).to(torch.bfloat16)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
    pos = torch.arange(8, dtype=torch.int64)[None, :].expand(2, 8)
    cos, sin = L.rope_cos_sin(pos, inv_freq)
    y = L.apply_rope(x, cos[:, :, None, :], sin[:, :, None, :])
    assert y.shape == x.shape and torch.isfinite(y).all()
    w1p = torch.ones(64, dtype=torch.bfloat16)
    n = L.rmsnorm(x, w1p)
    assert n.shape == x.shape and torch.isfinite(n).all()
