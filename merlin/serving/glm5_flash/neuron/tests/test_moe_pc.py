"""CPU tests (no device) of i15-gpu plan 1: routed experts on per-output-channel FP8 weights (`moe_pc.reencode`) with
per-token-row e4m3 activations in the prefill kernel (`moe_fp8_prefill_nki.moe_fp8_prefill_iprbq`, pc "wa"; the W-only
arm `_iprbw`) and the per-channel decode kernel (`moe_fp8_nki.moe_fp8_rows_tkg_pc`), under the NKI CPU simulator:

  reencode   c = the max block scale of each output column; the max block's bytes unchanged; |q'| <= 224; every
             element re-rounded once (RNE of the fp32 product); dequant error within half an e4m3 ulp of the column
  prefill    the kernel BIT FOR BIT equal to `moe_pc.emul_rows_sim` (the emulation in the simulator's fp32 order) at
             small shapes over M around the tile edges x routings, and at the production shapes (H 4096, I 2048) at
             E_L 9 / 10: slot tile counts 0..6 (odd / even nt: the pair's sentinel half), a hot expert (every row), a
             random routing with a partial last tile; both modes; every unrouted row bitwise the partial (bf16 and
             fp32 partials); and within 2e-4 of the fp64-order emulation `moe_pc.emul_routed`
  decode     the pc decode kernel at M 8 / 32 / 64 (no item, one item, 9 experts, a hot expert over several items)
             bit for bit equal to a numpy emulation of its dataflow in the simulator's order
  rows       determinism (a repeat is bitwise) and row independence (a row's output is bitwise unchanged when other
             rows' routing, and so the tile composition, changes; the row scales are row-local)
  dispatch   a per-channel shard routes prefill to `fp8_prefill_iprbq` (fp32 and bf16 partials) and decode to the pc
             kernel; `shard_ffn`-like dicts keep one FP8 copy and no block scales; the SBUF plan fits

    cd /tmp && python3 -m pytest -q -p no:cacheprovider /workspace/glmflash/neuron/tests/test_moe_pc.py
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import moe, moe_pc  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops import moe_fp8_prefill_nki as K  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests import test_moe_fp8 as TD  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.test_moe_fp8_prefill import inputs, routing, synthetic_weights  # noqa: E402

needs_nki = pytest.mark.skipif(moe._PREFILL is None, reason="nki / nkilib / libtorch_neuronx_lite not importable")


def bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def pc_weights(h, i, el, seed):
    return moe.to_pc(synthetic_weights(h, i, el=el, seed=seed))


def run_kernel(name, x, aff, w, sh):
    tok, trips = moe.prefill_tiles(aff)
    args = moe.prefill_kernel_args(x, aff, w, sh.clone(), tok, trips)
    return moe._prefill_kernel(name)[moe.KERNEL_PROGS](*args)[0].clone()


# --------------------------------------------------------------------------------------------- re-encode


def test_reencode_properties():
    w = synthetic_weights(512, 256, el=2, seed=11)
    q, c = moe_pc.reencode(w["w_gu"], w["w_gu_s"])
    s = w["w_gu_s"]
    assert q.dtype == torch.float8_e4m3fn and q.shape == w["w_gu"].shape and c.shape == (2, 512)
    assert torch.equal(c, s.amax(1).repeat_interleave(128, -1))
    assert float(q.float().abs().max()) <= 224.0
    E, K, N = q.shape
    qb, wb = q.view(E, K // 128, 128, N // 128, 128), w["w_gu"].view(E, K // 128, 128, N // 128, 128)
    top = s.argmax(1)  # [E, NB]: the block holding the column's max scale keeps its bytes
    for e in range(E):
        for nb in range(N // 128):
            kb = int(top[e, nb])
            assert torch.equal(qb[e, kb, :, nb].view(torch.uint8), wb[e, kb, :, nb].view(torch.uint8))
    r = (s / s.amax(1, keepdim=True))[:, :, None, :, None]
    exact = (wb.float() * r).to(torch.float8_e4m3fn)
    assert torch.equal(qb.view(torch.uint8), exact.view(torch.uint8))
    W = moe.dequant_blk(w["w_gu"], s, torch.float32)
    Wp = moe_pc.dequant_pc(q, c)
    err = (Wp - W).abs() / c[:, None, :]
    assert float(err.max()) <= 8.0 + 1e-6  # <= half an e4m3 ulp at the top binade (16 / 2), in units of c


def test_to_pc_keeps_one_copy_and_layout():
    w = synthetic_weights(512, 256, el=3, seed=2)
    w["gu_tiled"] = moe.GU_TILE_ROWS
    w["w_gu"] = moe.relayout_gu(w["w_gu"])
    p = moe.to_pc(w)
    assert moe.is_pc(p) and "w_gu_s" not in p and "w_dn_s" not in p
    assert p["w_gu"].shape == w["w_gu"].shape and p["w_gu"].dtype == torch.float8_e4m3fn
    q, c = moe_pc.reencode(moe.unrelayout_gu(w["w_gu"]), w["w_gu_s"])
    assert torch.equal(moe.unrelayout_gu(p["w_gu"]).view(torch.uint8), q.view(torch.uint8))
    assert torch.equal(p["w_gu_c"], c)


def test_chan_cols_layouts():
    E, H, I = 2, 4096, 2048
    g = torch.Generator().manual_seed(0)
    cgu, cdn = torch.rand(E, 2 * I, generator=g), torch.rand(E, H, generator=g)
    gc = moe.gu_chan_cols(cgu).view(E, 2, 128, 2, 8)  # [e, p, q, g, t]
    dc = moe.dn_chan_cols(cdn).view(E, 128, 4, 8)  # [e, q, G, t]
    for e, p, q, gg, t in ((0, 0, 0, 0, 0), (1, 1, 127, 1, 7), (0, 1, 5, 0, 3), (1, 0, 64, 1, 2)):
        assert gc[e, p, q, gg, t] == cgu[e, gg * I + p * (I // 2) + 8 * q + t]
    for e, q, G, t in ((0, 0, 0, 0), (1, 127, 3, 7), (0, 9, 2, 5)):
        assert dc[e, q, G, t] == cdn[e, 1024 * G + 8 * q + t]


def test_sbuf_plan_fits():
    for pc in ("w", "wa"):
        plan = K.sbuf_plan(4096, 2048, 10, True, "late", True, "pad", 16, True, pc)
        assert sum(plan.values()) <= K.sbuf_budget("late"), (pc, sum(plan.values()))
        assert "ring" not in plan and plan["panel"] == 16 * 1024
    assert sum(K.sbuf_plan(4096, 2048, 10, True, "late", True, "pad", 16, True, "wa").values()) < \
        sum(K.sbuf_plan(4096, 2048, 10, True, "late", True, "pad", 16, True).values())


# --------------------------------------------------------------------------------------------- prefill (simulator)

SMALL = [(M, kind) for M in (1, 127, 129, 300, 640) for kind in ("hot", "full", "random", "none")]


@needs_nki
@pytest.mark.parametrize("mode", ["wa", "w"])
@pytest.mark.parametrize("M,kind", SMALL)
def test_prefill_small_bitwise_emulation(M, kind, mode):
    h, i, el = 1024, 512, 9
    w = pc_weights(h, i, el, seed=7)
    x, sh = inputs(M, h, seed=M)
    shb = sh.to(torch.bfloat16)
    aff = routing(M, kind, seed=M + 5, el=el)
    name = "fp8_prefill_iprbq" if mode == "wa" else "fp8_prefill_iprbw"
    out = run_kernel(name, x, aff, w, shb)
    ref = moe_pc.emul_routed(x, aff, w, shb, mode, sim=True)
    assert out.dtype == torch.bfloat16 and torch.equal(bits(out), bits(ref)), int((bits(out) != bits(ref)).sum())
    unrouted = (aff == 0).all(1)
    assert torch.equal(bits(out[unrouted]), bits(shb[unrouted]))


def _counts_routing(M, el, seed):
    counts = (0, 1, 128, 129, 300, 0, 520, 384, 700, 0)[:el - 1] + (0,)  # tiles 0 1 1 2 3 0 5 3 6 .. 0
    g = torch.Generator().manual_seed(seed)
    aff = torch.zeros(M, el)
    for e, n in enumerate(counts):
        rows = torch.randperm(M, generator=g)[:n]
        aff[rows, e] = torch.rand(n, generator=g) + 0.1
    return aff


@needs_nki
@pytest.mark.parametrize("el", [9, 10])
@pytest.mark.parametrize("M,kind", [(700, "counts"), (300, "hot"), (1025, "random")])
def test_prefill_production_shapes_bitwise(el, M, kind):
    w = pc_weights(4096, 2048, el, seed=41)
    x, sh = inputs(M, seed=82)
    aff = _counts_routing(M, el, 81 + el) if kind == "counts" else routing(M, kind, seed=83, el=el)
    for sht in (sh.to(torch.bfloat16), sh):  # the served bf16 partial, and an fp32 partial (in place)
        out = run_kernel("fp8_prefill_iprbq", x, aff, w, sht)
        ref = moe_pc.emul_routed(x, aff, w, sht, "wa", sim=True)
        assert out.dtype == sht.dtype and torch.equal(bits(out), bits(ref)), int((bits(out) != bits(ref)).sum())
        r64 = moe_pc.emul_routed(x, aff, w, sht, "wa")
        routed = (aff != 0).any(1)
        rel = float((out.float() - r64.float())[routed].norm() / (r64.float() - sht.float())[routed].norm())
        assert rel <= 2e-4, rel
    if el == 10 and kind == "counts":
        out_w = run_kernel("fp8_prefill_iprbw", x, aff, w, sh.to(torch.bfloat16))
        ref_w = moe_pc.emul_routed(x, aff, w, sh.to(torch.bfloat16), "w", sim=True)
        assert torch.equal(bits(out_w), bits(ref_w))


@needs_nki
def test_prefill_deterministic_and_row_independent():
    h, i, el, M = 1024, 512, 9, 700
    w = pc_weights(h, i, el, seed=5)
    x, sh = inputs(M, h, seed=6)
    shb = sh.to(torch.bfloat16)
    aff = routing(M, "random", seed=7, el=el)
    a = run_kernel("fp8_prefill_iprbq", x, aff, w, shb)
    b = run_kernel("fp8_prefill_iprbq", x, aff, w, shb)
    assert torch.equal(bits(a), bits(b))
    aff2 = aff.clone()
    keep = torch.arange(M) < 350
    aff2[~keep] = routing(M, "full", seed=9, el=el)[~keep]  # other rows' routing (tile composition) changes
    x2 = x.clone()
    x2[~keep] = x2[~keep] * 7.0  # and their values (a shared scale would move)
    c = run_kernel("fp8_prefill_iprbq", x2, aff2, w, shb)
    assert torch.equal(bits(c[keep]), bits(a[keep]))


@needs_nki
def test_prefill_dispatch_on_pc_shard(monkeypatch):
    h, i, el, M = 1024, 512, 9, 256
    w = pc_weights(h, i, el, seed=1)
    x, sh = inputs(M, h, seed=2)
    aff = routing(M, "hot", seed=3, el=el)
    seen = []
    real = moe._prefill_kernel

    def spy(name):
        seen.append(name)
        return real(name)

    monkeypatch.setattr(moe, "_prefill_kernel", spy)
    for sht in (sh, sh.to(torch.bfloat16)):
        out = moe.routed_fp8_prefill(x, aff, w, sht.clone())
        assert out.dtype == sht.dtype
        ref = moe_pc.emul_routed(x, aff, w, sht, "w" if moe.PREFILL_PC_KERNEL == "fp8_prefill_iprbw" else "wa", sim=True)
        assert torch.equal(bits(out), bits(ref))
    assert [n for n in seen if n.startswith("fp8_prefill")] == [moe.PREFILL_PC_KERNEL] * 2, seen


# --------------------------------------------------------------------------------------------- decode (simulator)


def emulate_decode_pc(x, w, aff):
    """numpy emulation of `moe_fp8_rows_tkg_pc` per LNC program and work item in the simulator's order: the exact
    gather, per (g, t) one fp32 accumulation over the KB block rows of stationary(kb, g, t)^T @ x_g^T[kb] (float32
    numpy matmuls of the kernel's [128, 128] / [128, Tb] operands), x c[q, g, t]; silu(min(g, 10)) * clamp(u) * aff in
    fp32, one bf16 rounding; the exact scatter; per (window G, t) one fp32 accumulation over the program's IBh row
    blocks, acc_y += psum x c[q, G, t]. -> parts [2, H, M] fp32."""
    f32 = np.float32
    M = x.shape[0]
    EL, H, I2 = w["w_gu"].shape
    I = I2 // 2
    Tb = moe.item_rows(M)
    G_, GT_, affR, item_e, n = moe.row_items(aff, Tb)
    Wgu = moe.gu_natural(w).float().numpy()
    Wdn = w["w_dn"].float().numpy()
    gcol = w["w_gu_sc"].numpy()
    dcol = w["w_dn_sc"].numpy()
    xs = x.float().numpy()
    KB, P, Ih, IL = H // 128, 2, I // 2, 8
    IBh, NGD = Ih // 128, H // (128 * IL)
    parts = np.zeros((P, H, M), f32)

    def mm(st, mv):
        return np.matmul(np.ascontiguousarray(st, dtype=f32).T, np.ascontiguousarray(mv, dtype=f32))

    for p in range(P):
        acc_y = np.zeros((128, NGD, IL, M), f32)
        for j in range(int(n)):
            e = int(item_e[j])
            Gm = G_[j].float().numpy().reshape(M, Tb)
            xg = (xs.T @ Gm).astype(f32)
            affs = affR[j].numpy().reshape(128, Tb)
            gsc = gcol[e, p * 128 * 2 * IL:(p + 1) * 128 * 2 * IL].reshape(128, 2 * IL)
            acc = np.zeros((128, 2, IL, Tb), f32)
            for g in range(2):
                for t in range(IL):
                    cols = g * I + p * Ih + t + IL * np.arange(128)
                    a = None
                    for kb in range(KB):
                        r = mm(Wgu[e, kb * 128:(kb + 1) * 128][:, cols], xg[kb * 128:(kb + 1) * 128])
                        a = r if a is None else (a + r).astype(f32)
                    acc[:, g, t] = (a * gsc[:, g * IL + t:g * IL + t + 1]).astype(f32)
            sg = np.minimum(acc[:, 0], f32(10.0))
            sg = (sg / (f32(1.0) + np.exp(-sg))).astype(f32)
            su = np.clip(acc[:, 1], f32(-10.0), f32(10.0))
            hh = TD._bf16((sg * su).astype(f32) * affs[:, None, :])
            hs = np.zeros((Tb, Ih), f32)
            for t in range(IL):
                hs[:, IL * np.arange(128) + t] = hh[:, t, :].T
            hf = (hs.T @ GT_[j].float().numpy().reshape(Tb, M)).astype(f32)
            dsc = dcol[e].reshape(128, NGD * IL)
            for gq in range(NGD):
                for t in range(IL):
                    cols = gq * 1024 + t + IL * np.arange(128)
                    a = None
                    for ib in range(IBh):
                        rows = Wdn[e, p * Ih + ib * 128:p * Ih + (ib + 1) * 128]
                        r = mm(rows[:, cols], hf[ib * 128:(ib + 1) * 128])
                        a = r if a is None else (a + r).astype(f32)
                    acc_y[:, gq, t] = (acc_y[:, gq, t] + (a * dsc[:, gq * IL + t:gq * IL + t + 1]).astype(f32))
        flat = parts[p].reshape(-1)
        for q in range(128):
            for gq in range(NGD):
                off = q * IL * M + gq * 1024 * M
                flat[off:off + IL * M] = acc_y[q, gq].reshape(-1)
    return parts


@needs_nki
@pytest.mark.parametrize("T,kind", [(8, "none"), (8, "partial"), (32, "all9"), (64, "hot"), (64, "random")])
def test_decode_pc_bitwise_emulation(T, kind):
    x, w, aff = TD.synthetic(T, kind, seed=T * 10 + len(kind))
    wp = moe.to_pc(w)
    args = moe.kernel_args(x, aff, wp)
    parts = moe._FP8_ACTIVE_PC[moe.KERNEL_PROGS](*args)
    ref = emulate_decode_pc(x, wp, aff)
    assert np.array_equal(parts.numpy().view(np.int32), ref.view(np.int32)), float(np.abs(parts.numpy() - ref).max())
    y = moe.routed_fp8_active(x, aff, wp)  # the production call picks the pc kernel on a pc shard
    assert torch.equal(y, torch.from_numpy(ref.sum(0).T.copy()))
    if (aff != 0).any():
        r64 = moe_pc.emul_decode(x, aff, wp)
        assert float((y - r64).norm() / r64.norm()) <= 2e-4  # fp64 sums: a few bf16 h roundings differ
