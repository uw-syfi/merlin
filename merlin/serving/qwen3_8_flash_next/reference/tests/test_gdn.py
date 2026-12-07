"""GDN chunked (WY) form == token-by-token recurrence; conv incremental == full."""

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.reference.ops import gdn as G

from .conftest import rel_err


def _inputs(T, HV=6, HK=2, dk=16, dv=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    mixed = torch.randn(T, 2 * HK * dk + HV * dv, generator=g)
    q, k, v = G.gdn_split_qkv(mixed, HK, HV, dk, dv)
    a, b = torch.randn(T, HV, generator=g), torch.randn(T, HV, generator=g)
    gl, beta = G.gdn_gating(a, b, torch.randn(HV, generator=g), torch.randn(HV, generator=g))
    return q, k, v, gl, beta


@pytest.mark.parametrize("T,chunk", [(1, 64), (37, 16), (64, 64), (130, 64), (200, 32)])
@pytest.mark.parametrize("with_state", [False, True])
def test_chunked_equals_recurrent(T, chunk, with_state):
    q, k, v, g, beta = _inputs(T)
    s0 = torch.randn(6, 16, 8) if with_state else None
    o_r, s_r = G.gdn_recurrent(q, k, v, g, beta, s0, 16**-0.5)
    o_c, s_c = G.gdn_chunked(q, k, v, g, beta, s0, 16**-0.5, chunk_size=chunk)
    assert rel_err(o_c, o_r) < 1e-5
    assert rel_err(s_c, s_r) < 1e-5


def test_chunked_split_equals_whole():
    q, k, v, g, beta = _inputs(150, seed=1)
    o, s = G.gdn_chunked(q, k, v, g, beta, None, 0.25)
    o1, s1 = G.gdn_chunked(q[:70], k[:70], v[:70], g[:70], beta[:70], None, 0.25)
    o2, s2 = G.gdn_chunked(q[70:], k[70:], v[70:], g[70:], beta[70:], s1, 0.25)
    assert rel_err(torch.cat([o1, o2]), o) < 1e-5 and rel_err(s2, s) < 1e-5


def test_real_layer_chunked_equals_recurrent(model4):
    """Layer 0 GDN with real weights on a real-ish activation (48 V / 16 K heads, dim 128)."""
    cfg, w = model4.cfg, model4.layers[0]["gdn"]
    x = torch.randn(100, cfg.hidden_size) * 0.5
    y_c, st_c = model4.gdn_block(x, w, None, "chunked")
    y_r, st_r = model4.gdn_block(x, w, None, "recurrent")
    assert rel_err(y_c, y_r) < 1e-4
    assert rel_err(st_c.ssm, st_r.ssm) < 1e-4


def test_causal_conv_incremental():
    x, w = torch.randn(20, 12), torch.randn(12, 4)
    y, s = G.gdn_causal_conv1d(x, w, None)
    ys, st = [], None
    for t in range(20):
        yt, st = G.gdn_causal_conv1d(x[t : t + 1], w, st)
        ys.append(yt)
    assert torch.allclose(torch.cat(ys), y, atol=1e-6) and torch.allclose(st, s)
    ref = torch.nn.functional.conv1d(x.t()[None], w[:, None, :], padding=3, groups=12)[0, :, :20].t()
    assert torch.allclose(y, torch.nn.functional.silu(ref), atol=1e-5)
