"""CPU + NKI-sim tests for 6-bit per-channel E4M1 expert weight packing and NKI kernel (issue #46).

CPU tests run without the Neuron / NKI SDK installed (Tier-1 CI safe). NKI simulator tests are skipped
automatically when `nki` is not available.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from merlin.serving.ergo.neuron.ops import moe_e4m1_layout as L
from merlin.serving.ergo.sim.kernel_bench import run_kernel_bench
from merlin.serving.ergo.weights import mxfp4


def _rand_mxfp4_experts(rng: np.random.Generator, E: int, H: int, I: int, lo: int = 112, hi: int = 124):
    up_q4 = torch.from_numpy(rng.integers(0, 256, (E, I, H // 2), dtype=np.uint8))
    up_s = torch.from_numpy(rng.integers(lo, hi, (E, I, H // 32), dtype=np.uint8))
    dn_q4 = torch.from_numpy(rng.integers(0, 256, (E, H, I // 2), dtype=np.uint8))
    dn_s = torch.from_numpy(rng.integers(lo, hi, (E, H, I // 32), dtype=np.uint8))
    return up_q4, up_s, dn_q4, dn_s


@pytest.mark.parametrize("nk", [4, 8])
def test_e4m1_pack_unpack_roundtrip_and_size(nk: int):
    rng = np.random.default_rng(10 + nk)
    E, H, I = 2, 4096, 4096
    up_q4, up_s, dn_q4, dn_s = _rand_mxfp4_experts(rng, E, H, I, lo=112, hi=123)  # spread <= 10 -> bit-exact

    u_enc = mxfp4.encode_fp8(up_q4, up_s, gran="row", shift=5, layout="kn", scale_dtype="f32")
    d_enc = mxfp4.encode_fp8(dn_q4, dn_s, gran="row", shift=5, layout="kn", scale_dtype="f32")

    up_pk = L.up_e4m1_packed(u_enc.w, nprog=2, nk=nk, rne=True)
    dn_pk = L.down_e4m1_packed(d_enc.w, nprog=2, nk=nk, rne=True)

    # Exact 25% byte reduction (6 bits/weight vs 8 bits/weight)
    assert up_pk.numel() * up_pk.element_size() == (u_enc.w.numel() * 3) // 4
    assert dn_pk.numel() * dn_pk.element_size() == (d_enc.w.numel() * 3) // 4

    # Bit-exact roundtrip for d <= 11
    up_rec = L.up_e4m1_canonical(up_pk, H=H, nprog=2, nk=nk)
    dn_rec = L.down_e4m1_canonical(dn_pk, H=H, nprog=2, nk=nk)
    assert torch.equal(up_rec.view(torch.uint8), u_enc.w.view(torch.uint8))
    assert torch.equal(dn_rec.view(torch.uint8), d_enc.w.view(torch.uint8))


def test_e4m1_exactness_through_spread_11_and_tail_bound():
    """Verify mathematical guarantee: all 16 E2M1 codes are bit-exact in 6-bit E4M1 for d = g - e <= 11,
    and RNE tail error for d = 12..15 is <= 2^-8 / 192 (~2.04e-5 of channel max)."""
    e2m1 = torch.tensor(mxfp4.E2M1_VALUES, dtype=torch.float32)
    shift = 5
    ch_max = 6.0 * (2.0**shift)
    for d in range(16):
        exact = e2m1 * (2.0 ** (shift - d))
        u8 = exact.to(torch.float8_e4m3fn).view(torch.uint8).numpy()
        q_rne = torch.from_numpy(L.round_e4m1_u8(u8, rne=True)).view(torch.float8_e4m3fn).float()
        rel_err = float((q_rne - exact).abs().max()) / ch_max
        if d <= 11:
            assert rel_err == 0.0, f"expected bit-exact for d={d}, got {rel_err}"
            assert int((u8 & 3).sum()) == 0
        else:
            assert rel_err <= 2.1e-5, f"tail error too large for d={d}: {rel_err}"


def test_e4m1_kernel_bench_ref_smoke():
    row = run_kernel_bench("moe_e4m1_probe", backend="ref", tiny=True, seed=0)
    assert row.args["weight_dtype"] == "e4m1_6bit"
    assert row.args["hidden_size"] == 4096


@pytest.mark.parametrize("nk,ctc,interleave_c,prefetch", [(8, True, True, False), (4, False, False, True)])
def test_e4m1_nki_simulate_matches_fp8_and_oracle(nk: int, ctc: bool, interleave_c: bool, prefetch: bool):
    nki = pytest.importorskip("nki")
    ml_dtypes = pytest.importorskip("ml_dtypes")
    from merlin.serving.ergo.neuron.ops.moe_e4m1_probe_nki import expert_ffn_e4m1_6bit, expert_ffn_fp8_ctrl

    rng = np.random.default_rng(7)
    E_L, H, I, Tb, W = 2, 4096, 4096, 4, 2
    up_q4, up_s, dn_q4, dn_s = _rand_mxfp4_experts(rng, E_L, H, I, lo=112, hi=123)
    x_t = torch.from_numpy((rng.standard_normal((W, Tb, H)) * 0.3).astype(np.float32)).to(torch.bfloat16)
    item_e = np.array([[0], [1], [0]], dtype=np.int32)
    n_items = np.array([[W]], dtype=np.int32)

    u_enc = mxfp4.encode_fp8(up_q4, up_s, gran="row", shift=5, layout="kn", scale_dtype="f32")
    d_enc = mxfp4.encode_fp8(dn_q4, dn_s, gran="row", shift=5, layout="kn", scale_dtype="f32")
    e4m1_args = L.e4m1_kernel_args(u_enc.w, u_enc.scale, d_enc.w, d_enc.scale, nprog=2, nk=nk, rne=True)
    fp8_args = L.fp8_ctrl_kernel_args(u_enc.w, u_enc.scale, d_enc.w, d_enc.scale, nprog=2)

    xk = x_t.float().numpy().astype(ml_dtypes.bfloat16).reshape(W, Tb * H)
    raw_6b = np.asarray(
        nki.simulate(nki.jit(expert_ffn_e4m1_6bit))[2](
            xk, e4m1_args["upw"].numpy(), e4m1_args["dnw"].numpy(), e4m1_args["ups2"].numpy(),
            item_e, n_items, nk=nk, ctc=ctc, interleave_c=interleave_c, prefetch=prefetch,
        )
    )
    raw_8b = np.asarray(
        nki.simulate(nki.jit(expert_ffn_fp8_ctrl))[2](
            xk, fp8_args["upw"].numpy(), fp8_args["dnw"].numpy(), fp8_args["ups2"].numpy(),
            item_e, n_items, nk=4, ctc=ctc,
        )
    )
    # Bit-exact parity with 8-bit FP8 control for d <= 11
    np.testing.assert_array_equal(raw_6b, raw_8b)

    # And < 1e-4 rel_l2 vs exact FP32 MXFP4 oracle
    y_6b = raw_6b.reshape(2, W, Tb, H).sum(0)
    dns = e4m1_args["dns"].numpy()
    for w in range(W):
        e = int(item_e[w, 0])
        got = y_6b[w] * dns[e][None, :]
        ref = L.reference_ffn(x_t[w], up_q4[e], up_s[e], dn_q4[e], dn_s[e]).numpy()
        rel_l2 = float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-12))
        assert rel_l2 < 1e-4, f"item {w} rel_l2={rel_l2}"
