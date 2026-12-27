"""Batched drafter ring attention (dspark/ring_b.py, attn's C1 ring kernel with a static slot loop) on the NKI
simulator == attn_draft.ring_attn_ref per slot (prop_layers_b's torch einsums): every slot attends only its own ring
segment (stored positions in (qpos - window, apos); free / stale entries masked) and its block's own keys (causal)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nki")


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


@pytest.mark.parametrize("B,RS,window,N,a0", [(4, 384, 256, 3, 7), (3, 512, 384, 3, 7),
                                               (2, 4224, 4096, 6, 40000), (2, 32896, 32768, 6, 80000)])
def test_ring_attn_b(B, RS, window, N, a0):
    """(the last: the served C32 rings - window 32,768 at n 6 -, wrapped: positions far past the ring length)"""
    from merlin.serving.ergo.dspark import ring_b as RB
    from merlin.serving.ergo.neuron.ops import attn_draft as AD

    torch.manual_seed(5)
    kvh, gq, D = 1, 4, 128
    ring = RS - 1
    RP = torch.full((B * RS,), -(1 << 30), dtype=torch.long)
    apos = torch.tensor([a0 + 101 * b for b in range(B)])  # slot b holds positions < apos[b] (some beyond the window)
    for b in range(B):
        for p in range(max(0, int(apos[b]) - ring), int(apos[b])):
            RP[b * RS + p % ring] = p
        RP[b * RS + (int(apos[b]) + 2) % ring] = int(apos[b]) + 2  # a stale future entry (masked: >= apos)
    RK = (torch.randn(kvh, D, B * RS) * 0.5).bfloat16()
    RV = torch.randn(B * RS, kvh, D).bfloat16()
    qg = torch.randn(B, N, kvh, gq, D)
    kk = torch.randn(B, N, kvh, D) * 0.5
    v = torch.randn(B, N, kvh, D)
    qpos = apos[:, None] + torch.arange(N)[None, :]
    scale = D ** -0.5
    got = RB.ring_attn_b(qg, RK, RV, RP, kk, v, apos, qpos, window, scale)
    for b in range(B):
        seg = slice(b * RS, (b + 1) * RS)
        want = AD.ring_attn_ref(qg[b], RK[:, :, seg], RV[seg], RP[seg], kk[b], v[b], apos[b:b + 1], qpos[b], window,
                                scale)
        e = _rel(got[b], want)
        print("RING_B", B, RS, window, b, e)
        assert e < 2e-2, (b, e)


def test_self_test_passes_and_fails():
    """The start-up self-test on the simulator: passes on the kernel and leaves the rings zeroed; raises when the kernel's
    output is off."""
    from merlin.serving.ergo.dspark import ring_b as RB

    window, B, N, gq = 256, 3, 6, 4
    RK, RV = torch.ones(1, 128, B * (window + 128)).bfloat16(), torch.ones(B * (window + 128), 1, 128).bfloat16()
    assert RB.self_test(RK, RV, N, gq, window) < 2e-2
    assert not RK.any() and not RV.any()
    with pytest.raises(RuntimeError, match="self-test failed: slot"):
        RB.self_test(RK, RV, N, gq, window, tol=1e-9)
