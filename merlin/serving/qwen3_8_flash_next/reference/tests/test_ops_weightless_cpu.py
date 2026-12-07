"""Weightless Tier-1 CPU unit tests for Qwen3.8-Flash-Next reference ops & service profiles (no weights or SDK)."""

from __future__ import annotations

import torch

from merlin.serving.qwen3_8_flash_next.reference.ops import gdn, moe, norms, rope
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES, WORLD


def test_gdn_chunked_matches_recurrent():
    g = torch.Generator().manual_seed(0)
    T, HV, dk, dv = 32, 4, 16, 16
    q = norms.l2_norm(torch.randn(T, HV, dk, generator=g))
    k = norms.l2_norm(torch.randn(T, HV, dk, generator=g))
    v = torch.randn(T, HV, dv, generator=g)
    decay = -torch.rand(T, HV, generator=g) * 1.2
    beta = torch.sigmoid(torch.randn(T, HV, generator=g))
    s0 = torch.randn(HV, dk, dv, generator=g) * 0.1
    scale = dk**-0.5

    o_rec, s_rec = gdn.gdn_recurrent(q, k, v, decay, beta, s0, scale)
    o_chk, s_chk = gdn.gdn_chunked(q, k, v, decay, beta, s0, scale, chunk_size=16)

    assert torch.allclose(o_chk, o_rec, atol=1e-4, rtol=1e-3)
    assert torch.allclose(s_chk, s_rec, atol=1e-4, rtol=1e-3)


def test_moe_router_and_routed_experts():
    g = torch.Generator().manual_seed(1)
    T, H, E, I, K = 6, 32, 8, 16, 2
    x = torch.randn(T, H, generator=g)
    gate_w = torch.randn(E, H, generator=g) * 0.1
    gate_up = torch.randn(E, 2 * I, H, generator=g) * 0.1
    down = torch.randn(E, H, I, generator=g) * 0.1

    w, ids, logits = moe.moe_router(x, gate_w, top_k=K, renormalize=True)
    assert w.shape == (T, K) and ids.shape == (T, K) and logits.shape == (T, E)
    assert torch.allclose(w.sum(dim=-1), torch.ones(T), atol=1e-5)

    out = moe.routed_experts(x, w, ids, gate_up, down)
    assert out.shape == (T, H) and torch.isfinite(out).all()


def test_norms_and_rope():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(4, 8, 32, generator=g)
    w = torch.ones(32)
    assert torch.isfinite(norms.rms_norm(x, w, 1e-6)).all()
    assert torch.isfinite(norms.gemma_rms_norm(x, torch.zeros(32), 1e-6)).all()

    pos = torch.arange(4, dtype=torch.int64)
    cos, sin = rope.rope_cos_sin(pos, rotary_dim=16, theta=10000.0)
    y = rope.apply_rope_neox(x, cos, sin)
    assert y.shape == x.shape and torch.isfinite(y).all()


def test_service_profiles_invariants():
    assert set(PROFILES) == {"A", "B"}
    for name, p in PROFILES.items():
        assert p.attn_dp * p.attn_tp == WORLD, name
        cfg = p.config_json()
        assert cfg["profile"] == name
