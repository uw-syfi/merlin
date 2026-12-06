"""CPU tests (NKI simulator, no device) of plan 4 step 1's one-item-per-expert per-channel decode kernel
(`moe_pc1_nki.moe_fp8_rows_tkg_pc1`) at the production shapes (H 4096, I 2048, E_L 12, LNC2):

  layouts   relayout_gu_pc1 / gu_cc / dn_cc / x_kp / tables against explicit index loops
  kernel    M 64 / 128 (random routing; a hot expert with all rows plus one with > 64 rows; a single row; no item;
            every expert from every row; real decode routing of layers 3 / 22 / 44 mapped onto the critical rank's
            12 decode slots): the simulated kernel bit for bit equal to `moe_pc1.emulate` (the kernel's dataflow in
            the simulator's order) and within 2e-4 (rel, routed rows) of `moe_pc1.reference` (`moe_pc.emul_rows`, W
            only, fp64 sums); unrouted rows exactly 0; a repeat bitwise

    cd /tmp && python3 -m pytest -q -p no:cacheprovider <repo>/glmflash/neuron/tests/test_moe_pc1.py
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import moe_pc1 as P  # noqa: E402

H, I, EL = 4096, 2048, 12
ROOT = Path(__file__).resolve().parents[5]


def _kernel():
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.glm5_flash.neuron.ops.moe_pc1_nki import moe_fp8_rows_tkg_pc1

    return wrap_nki(nki.jit(moe_fp8_rows_tkg_pc1))


def weights(seed: int, el: int = EL, h: int = H, i: int = I) -> dict:
    """Random block-scaled FP8 experts (|w| <= 224, block scales ~1e-3) re-encoded per channel (`moe_pc1.to_pc`)."""
    g = torch.Generator().manual_seed(seed)
    f8 = lambda *s: (torch.randn(*s, generator=g) * 40).clamp(-224, 224).to(torch.float8_e4m3fn)  # noqa: E731
    w = dict(w_gu=f8(el, h, 2 * i), w_gu_s=torch.rand(el, h // 128, 2 * i // 128, generator=g) * 2e-3 + 1e-4,
             w_dn=f8(el, i, h), w_dn_s=torch.rand(el, i // 128, h // 128, generator=g) * 2e-3 + 1e-4)
    return P.to_pc(w)


def routing(M: int, kind: str, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    aff = torch.zeros(M, EL)
    if kind == "none":
        return aff
    if kind == "full":
        return torch.rand(M, EL, generator=g) + 0.1
    if kind == "one":  # a single row, two experts
        aff[M // 2, 3] = 0.7
        aff[M // 2, 10] = 0.3
        return aff
    if kind == "random":  # ~2.7 of the 12 slots per row (8 of 288 experts, a rank holding ~1/32 + copies)
        sel = torch.rand(M, EL, generator=g) < 0.22
        aff[sel] = torch.rand(int(sel.sum()), generator=g) + 0.1
        return aff
    if kind == "hot":  # slot 4 from every row, slot 9 from > 64 rows, slot 0 from 17 rows, slot 11 from 1
        aff[:, 4] = torch.rand(M, generator=g) + 0.1
        r9 = torch.randperm(M, generator=g)[:min(M, 65 if M >= 128 else M - 3)]
        aff[r9, 9] = torch.rand(len(r9), generator=g) + 0.1
        r0 = torch.randperm(M, generator=g)[:17]
        aff[r0, 0] = torch.rand(17, generator=g) + 0.1
        aff[5, 11] = 0.5
        return aff
    raise ValueError(kind)


def real_routing(L: int, M: int, step: int = 3, key: str = "generic_d16", seed: int = 0) -> torch.Tensor:
    """Real decode top-8 ids (`scripts/data/gpu_p4/p4_routing_j8.npz`, non-evaluator prompts; M 128 = two
    consecutive steps' rows, the MTP verify pair) of MoE layer L, the owner rule at one item per expert (Tb = M), the
    critical rank's 12 decode slots -> aff [M, 12] (synthetic positive weights)."""
    from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL

    z = np.load(ROOT / "scripts/data/gpu_p4/p4_routing_j8.npz")[key]  # [S, 42, 64, 8]
    li = L - PL.MOE_LAYERS[0]
    ids = np.concatenate([z[step + s, li] for s in range(-(-M // z.shape[2]))], 0)[:M]
    return P.rank_aff(ids, L, seed=seed)[0]


def bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32).view(np.int32)


def test_layouts():
    g = torch.Generator().manual_seed(0)
    E, h, i = 2, 1024, 512
    w = torch.randint(0, 255, (E, h, 2 * i), generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)
    t = P.relayout_gu_pc1(w).view(torch.uint8).reshape(E, -1)
    Ih, KT, R = i // 2, h // 128 // P.GR, P.GR
    wu = w.view(torch.uint8)
    for e, p, gg, j, k, r, ii in ((0, 0, 0, 0, 0, 0, 0), (1, 1, 1, KT - 1, 127, R - 1, Ih - 1), (0, 1, 0, 1, 5, 2, 9)):
        off = ((((p * 2 + gg) * KT + j) * 128 + k) * R + r) * Ih + ii
        assert t[e, off] == wu[e, (j * R + r) * 128 + k, gg * i + p * Ih + ii]
    c = torch.rand(E, 2 * i, generator=g) * 1e-3
    cc = P.gu_c3(c).view(E, 2, 3, 2, Ih).float()
    for e, p, gg, ii in ((0, 0, 0, 0), (1, 1, 1, Ih - 1), (0, 1, 0, 77)):
        v = cc[e, p, :, gg, ii]
        assert (v[0] + v[1]) + v[2] == c[e, gg * i + p * Ih + ii]
    d = torch.rand(E, h, generator=g) * 1e-3
    dc = P.dn_c3(d).view(E, 3, h).float()
    assert (dc[1, 0, 300] + dc[1, 1, 300]) + dc[1, 2, 300] == d[1, 300]
    x = torch.randn(5, h, generator=g)
    xk = P.x_kp(x).view(128, h // 128, 5)
    assert xk[9, 2, 4] == x[4, 2 * 128 + 9]
    aff = torch.zeros(6, 4)
    aff[1, 2], aff[3, 2], aff[0, 0] = 0.5, 0.25, 1.0
    affC, ie, n, ef = P.tables(aff, rows=[0, 1, 2, 7])
    assert int(n) == 2 and ie.view(-1).tolist() == [0, 2, 0, 0, 0] and int(ef) == 0
    assert torch.equal(affC[1], aff[:, 2]) and torch.equal(affC[0], aff[:, 0]) and not affC[2:].any()


CASES = [(64, "random"), (128, "random"), (128, "hot"), (64, "hot"), (128, "one"), (128, "none"), (128, "full"),
         (128, "real3"), (128, "real22"), (128, "real44"), (64, "real22")]


@pytest.mark.parametrize("M,kind", CASES)
def test_kernel_bitwise_and_reference(M, kind):
    w = weights(seed=M + len(kind))
    if kind.startswith("real"):
        aff = real_routing(int(kind[4:]), M)
    else:
        aff = routing(M, kind, seed=M * 3 + len(kind))
    x = (torch.randn(M, H, generator=torch.Generator().manual_seed(M)) * 0.5).to(torch.bfloat16)
    kw = P.kernel_weights(w)
    args = P.kernel_args(x, aff, kw)
    t0 = time.time()
    parts = _kernel()[2](*args).numpy().copy()
    sim_s = time.time() - t0
    ref = P.emulate(x, aff, w)
    y = torch.from_numpy(parts.sum(0).copy())
    routed = (aff != 0).any(1)
    r64 = P.reference(x, aff, w)
    rec = dict(M=M, kind=kind, items=int(args[-2]), sim_s=round(sim_s, 1),
               bitwise=bool(np.array_equal(bits(parts), bits(ref))),
               max_abs_vs_emul=float(np.abs(parts - ref).max()))
    if routed.any():
        rec["rel_vs_ref"] = float((y[routed] - r64[routed]).norm() / r64[routed].norm())
        rec["max_rows_one_expert"] = int((aff != 0).sum(0).max())
    print("PC1", json.dumps(rec), flush=True)
    assert rec["bitwise"], rec
    assert not y[~routed].any()
    if routed.any():
        assert rec["rel_vs_ref"] <= 2e-4, rec
    else:
        assert int(args[-2]) == 0
    if kind == "hot":
        assert rec["max_rows_one_expert"] == M


@pytest.mark.parametrize("M,kind", [(128, "hot"), (64, "random")])
def test_m128pc_arm_reference(M, kind):
    """The microbench's Tb-16 per-channel arm (`bench.moe_fp8_m128_nki.moe_fp8_rows_tkg_m128_pc`) within 2e-4 of the
    same reference."""
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.glm5_flash.neuron.ops.moe_fp8_m128_nki import moe_fp8_rows_tkg_m128_pc
    from merlin.serving.glm5_flash.neuron.ops import moe

    w = weights(seed=M + 1)
    aff = routing(M, kind, seed=M + 2)
    x = (torch.randn(M, H, generator=torch.Generator().manual_seed(M + 3)) * 0.5).to(torch.bfloat16)
    wk = dict(w, w_gu_sc=P.gu_chan_cols(w["w_gu_c"]), w_dn_sc=P.dn_chan_cols(w["w_dn_c"]))
    args = moe.kernel_args(x, aff, wk)
    y = wrap_nki(nki.jit(moe_fp8_rows_tkg_m128_pc))[2](*args).sum(0).t()
    routed = (aff != 0).any(1)
    r64 = P.reference(x, aff, w)
    rel = float((y[routed] - r64[routed]).norm() / r64[routed].norm())
    print("M128PC", json.dumps(dict(M=M, kind=kind, items=int(args[-2]), rel_vs_ref=rel)), flush=True)
    assert rel <= 2e-4 and not y[~routed].any()
