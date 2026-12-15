"""CPU & faithful LNC2 NKI-ISA verifier tests for:
  - Target 1: HC V2/V3 (`hc_nki.py` contiguous `[P, HC, 128, JC*RP]` & `[P, 320, 4*HH]` weights, explicit
    `dge_mode=none` / Static+Sync `v3_st_sp` / 3-queue `v3_hw3`, ping-pong `sig`/`pst`, ablations, opt-in FP8).
  - Target 2: GDN Decode (`gdn_layer_nki.py` `d2h2`, `d2h3a`, `d2h3` 6x32KB contiguous 2D `hkv` + 3-engine ping-pong
    commit + separated conv + early PB0 evacuation, `d2p` `pkhv` 1x196KB 2D, DMA floors, ablations, opt-in FP8).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import (
    config as cfg_mod,
    decode_pd as DP,
    weights as W_mod,
)
from merlin.serving.qwen3_8_flash_next.neuron.ops import (
    gdn as G,
    gdn_layer as GL,
    hyperconnection as HC_ops,
)
from merlin.serving.qwen3_8_flash_next.neuron.tests._nki_cpu_verifier import (
    load_nki_module,
    run_nki_lnc2,
)
from merlin.serving.qwen3_8_flash_next.service import pd_geometry

BF16 = torch.bfloat16
F32 = torch.float32
F8 = torch.float8_e4m3fn


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double(), b.double()
    return float((af - bf).norm() / bf.norm().clamp_min(1e-30))


def _assert_no_trainium_exp15(t: torch.Tensor):
    assert t.dtype == F8, t.dtype
    u8 = t.contiguous().view(torch.uint8)
    bad = int(((u8 & 0x78) == 0x78).sum().item())
    assert bad == 0, f"Found {bad} Trainium float8_e4m3 exponent-15 (Inf/NaN) bytes!"


def _synth_hc_weights(H: int = 2560, final: bool = False, seed: int = 1234) -> dict:
    g = torch.Generator().manual_seed(seed)
    D = HC_ops.HC * H
    w = {
        "norm": torch.randn(D, generator=g) * 0.1,
        "down": torch.randn(HC_ops.RANK, D, generator=g) * 0.02,
        "up": torch.randn(D, HC_ops.RANK, generator=g) * 0.02,
        "inject": None if final else torch.randn(HC_ops.HC, D, generator=g) * 0.02,
    }
    return HC_ops.shard_hc_weights({k: (v.bfloat16() if v is not None else None) for k, v in w.items()})


def _synth_gdn_rank_weights(H: int = 2560, hk: int = 4, hv: int = 12, seed: int = 4646) -> tuple[dict, G.GDNDims]:
    """One TP4 rank's `shard_gdn_weights` dict (HK=4, HV=12 -> Kp=2, Hp=6 per NC on LNC2)."""
    g = torch.Generator().manual_seed(seed)
    d = 128
    C = (2 * hk + hv) * d

    def rn(*s, sc):
        return (torch.randn(*s, generator=g) * sc).bfloat16()

    w = {
        "qkv": rn(C, H, sc=H ** -0.5),
        "z": rn(hv * d, H, sc=H ** -0.5),
        "b": rn(hv, H, sc=H ** -0.5),
        "a": rn(hv, H, sc=H ** -0.5),
        "conv": rn(C, 4, sc=0.3),
        "A_log": torch.log(torch.rand(hv, generator=g) * 15 + 1),
        "dt_bias": torch.randn(hv, generator=g) * 0.5,
        "norm": (1 + 0.1 * torch.randn(d, generator=g)).bfloat16(),
        "out": rn(H, hv * d, sc=(hv * d) ** -0.5),
    }
    dims = G.GDNDims(hidden=H, hk=hk, hv=hv, dk=d, dv=d)
    return w, dims


# ============================================================================================= TARGET 1: HC V2 / V3
def test_hc_nki_ast_and_sdk233_invariants():
    """Verify hc_nki.py obeys SDK 2.33 invariants: explicit dge_mode on static transfers, B03 distinct entries,
    B07 zero oob_mode.skip, exact R=320 trim, DMA-first weight loading, and V3 unpadded contiguous HBM savings."""
    src_path = Path(__file__).resolve().parents[1] / "ops" / "hc_nki.py"
    src = src_path.read_text()
    tree = ast.parse(src)
    fns = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for name in ("hc_mix_kernel", "hc_combine_mix_kernel", "hc_mix_kernel_fp8", "hc_combine_mix_kernel_fp8",
                 "make_hc_kernel"):
        assert name in fns, f"Missing B03 HC entry {name}"
    assert "oob_mode.skip" not in src
    assert "dge_mode=nisa.dge_mode.none" in src
    assert "krs = [min(PMAX, R - kc * PMAX)" in src
    assert "nisa.memset(dst=lora" not in src
    assert src.index("_load_wd_w1(") < src.index("op=nl.square")

    # V3 contiguous layout saves 64 padded rows of up even in HBM (-1.31 MB/module = -127 MB/rank!)
    w = _synth_hc_weights(H=2560, final=False, seed=7)
    w_v2 = HC_ops.prep_nki(w, nprog=2, fp8_w=False, layout="v2")
    w_v3 = HC_ops.prep_nki(w, nprog=2, fp8_w=False, layout="v3")
    assert w_v3["nki_wd"].shape == (2, 4, 128, 10 * 324)
    assert w_v3["nki_up"].shape == (2, 320, 4 * 1280)
    saved_bytes = (w_v2["nki_up"].numel() - w_v3["nki_up"].numel()) * 2
    assert saved_bytes == 2 * 64 * 4 * 1280 * 2  # 1,310,720 B per module


@pytest.mark.parametrize("N", [1, 2, 16, 64, 96, 128, 160])
@pytest.mark.parametrize("final", [False, True])
def test_hc_nki_bf16_v3_default_lnc2_verifier(N, final):
    """Real `hc_nki.py` default V3 BF16 kernels (`hc_mix_kernel`, `hc_combine_mix_kernel`) executed via LNC2 CPU
    verifier across odd, decode, full-tile, and multi-tile prefill row counts vs torch reference."""
    mod = load_nki_module("hc_nki.py")
    H = 2560 if (N == 64 and not final) else 512
    w = _synth_hc_weights(H=H, final=final, seed=100 + N + (17 if final else 0))
    wp = HC_ops.prep_nki(w, nprog=2, fp8_w=False, layout="v3")
    g = torch.Generator().manual_seed(200 + N)
    D = HC_ops.HC * H
    x = (torch.randn(N, D, generator=g) * 0.5).bfloat16()
    y = (torch.randn(N, H, generator=g) * 0.5).bfloat16()
    ij = torch.randn(N, HC_ops.HC, generator=g).bfloat16()

    got_mix = run_nki_lnc2(mod.hc_mix_kernel, x, wp["nki_wd"], wp["nki_up"], wp["nki_w1"], nprog=2)
    ref_mixed, ref_inj = HC_ops.call_mix(HC_ops.hc_mix_torch, x, w)
    if final:
        assert isinstance(got_mix, torch.Tensor)
        assert _rel_l2(got_mix, ref_mixed) < 5e-3
    else:
        got_m, got_i = got_mix
        assert _rel_l2(got_m, ref_mixed) < 5e-3 and _rel_l2(got_i, ref_inj) < 5e-3

    got_cm = run_nki_lnc2(mod.hc_combine_mix_kernel, x, y, ij, wp["nki_wd"], wp["nki_up"], wp["nki_w1"], nprog=2)
    ref_new, ref_m2, ref_i2 = HC_ops.make_combine_mix(HC_ops.hc_mix_torch)(
        x, y, ij, w["norm"], w["down"], w["up"], w.get("inject"))
    if final:
        got_new, got_m2 = got_cm
        assert _rel_l2(got_new, ref_new) < 5e-3 and _rel_l2(got_m2, ref_m2) < 5e-3
    else:
        got_new, got_m2, got_i2 = got_cm
        assert _rel_l2(got_new, ref_new) < 5e-3 and _rel_l2(got_m2, ref_m2) < 5e-3 and _rel_l2(got_i2, ref_i2) < 5e-3


def test_hc_nki_all_variants_and_ablations_lnc2_verifier():
    """All 4 HC BF16 variants (`v2`, `v3_st`, `v3_st_sp`, `v3_hw3`) match torch reference (`< 5e-3`) AND are
    bitwise identical to one another; all 5 HC phase-ablation kernels execute cleanly across LNC2."""
    mod = load_nki_module("hc_nki.py")
    H, N = 512, 64
    w = _synth_hc_weights(H=H, final=False, seed=250)
    wp_by_lay = {lay: HC_ops.prep_nki(w, nprog=2, fp8_w=False, layout=lay) for lay in ("v2", "v3")}
    g = torch.Generator().manual_seed(251)
    x = (torch.randn(N, HC_ops.HC * H, generator=g) * 0.5).bfloat16()
    y = (torch.randn(N, H, generator=g) * 0.5).bfloat16()
    ij = torch.randn(N, HC_ops.HC, generator=g).bfloat16()
    ref_new, ref_m, ref_i = HC_ops.make_combine_mix(HC_ops.hc_mix_torch)(
        x, y, ij, w["norm"], w["down"], w["up"], w["inject"])
    ref_m0, ref_i0 = HC_ops.call_mix(HC_ops.hc_mix_torch, x, w)

    cm_outs, mx_outs = {}, {}
    for variant in mod.HC_VARIANTS:
        wp = wp_by_lay["v2" if variant == "v2" else "v3"]
        got_cm = run_nki_lnc2(mod.HC_CMIX_KERNELS[variant], x, y, ij, wp["nki_wd"], wp["nki_up"], wp["nki_w1"], nprog=2)
        assert _rel_l2(got_cm[0], ref_new) < 5e-3
        assert _rel_l2(got_cm[1], ref_m) < 5e-3
        assert _rel_l2(got_cm[2], ref_i) < 5e-3
        cm_outs[variant] = got_cm

        got_mx = run_nki_lnc2(mod.HC_MIX_KERNELS[variant], x, wp["nki_wd"], wp["nki_up"], wp["nki_w1"], nprog=2)
        assert _rel_l2(got_mx[0], ref_m0) < 5e-3 and _rel_l2(got_mx[1], ref_i0) < 5e-3
        mx_outs[variant] = got_mx

    for variant in ("v3_st", "v3_st_sp", "v3_hw3"):
        for a, b in zip(cm_outs["v2"], cm_outs[variant]):
            assert torch.equal(a.view(torch.int16), b.view(torch.int16)), f"cmix {variant} != v2"
        for a, b in zip(mx_outs["v2"], mx_outs[variant]):
            assert torch.equal(a.view(torch.int16), b.view(torch.int16)), f"mix {variant} != v2"

    wp_v3 = wp_by_lay["v3"]
    for ab in mod.HC_ABLATES:
        out = run_nki_lnc2(mod.HC_ABLATE_CMIX_KERNELS[ab], x, y, ij, wp_v3["nki_wd"], wp_v3["nki_up"], wp_v3["nki_w1"], nprog=2)
        assert len(out) == 3 and all(bool(torch.isfinite(t.float()).all()) for t in out), ab


@pytest.mark.parametrize("N,H,final", [(1, 512, False), (64, 2560, False), (64, 2560, True)])
def test_hc_nki_fp8_weights_prep_dev_and_lnc2_verifier(N, H, final, monkeypatch):
    """Verify opt-in FP8 E4M3 HC weights: zero exp-15 bytes, ~2x reduction, `_dev` preserves float8_e4m3fn."""
    mod = load_nki_module("hc_nki.py")
    w = _synth_hc_weights(H=H, final=final, seed=300 + N + (11 if final else 0))

    monkeypatch.setenv(HC_ops.HC_FP8_W_ENV, "1")
    assert HC_ops.hc_fp8_weights_enabled()
    wp_bf = HC_ops.prep_nki(w, nprog=2, fp8_w=False, layout="v3")
    wp_f8 = HC_ops.prep_nki(w, nprog=2, layout="v3")

    _assert_no_trainium_exp15(wp_f8["nki_wd"])
    _assert_no_trainium_exp15(wp_f8["nki_up"])
    bf_bytes = wp_bf["nki_wd"].numel() * 2 + wp_bf["nki_up"].numel() * 2
    f8_bytes = (wp_f8["nki_wd"].numel() + wp_f8["nki_up"].numel()
                + (wp_f8["nki_s_wd"].numel() + wp_f8["nki_s_up"].numel()) * 4)
    assert f8_bytes < bf_bytes * 0.52, (f8_bytes, bf_bytes)

    dev_d = W_mod._dev({k: wp_f8[k] for k in ("nki_wd", "nki_up", "nki_w1", "nki_s_wd", "nki_s_up")}, "cpu")
    assert dev_d["nki_wd"].dtype == F8 and dev_d["nki_up"].dtype == F8

    g = torch.Generator().manual_seed(400 + N)
    x = (torch.randn(N, HC_ops.HC * H, generator=g) * 0.5).bfloat16()
    y = (torch.randn(N, H, generator=g) * 0.5).bfloat16()
    ij = torch.randn(N, HC_ops.HC, generator=g).bfloat16()

    got_cm = run_nki_lnc2(mod.hc_combine_mix_kernel_fp8, x, y, ij, wp_f8["nki_wd"], wp_f8["nki_up"], wp_f8["nki_w1"],
                          wp_f8["nki_s_wd"], wp_f8["nki_s_up"], nprog=2)
    ref_new, ref_m2, ref_i2 = HC_ops.make_combine_mix(HC_ops.hc_mix_torch)(
        x, y, ij, w["norm"], w["down"], w["up"], w.get("inject"))
    if final:
        assert _rel_l2(got_cm[0], ref_new) < HC_ops.SELF_TEST_TOL
        assert _rel_l2(got_cm[1], ref_m2) < HC_ops.SELF_TEST_TOL_FP8_MIXED
    else:
        assert _rel_l2(got_cm[0], ref_new) < HC_ops.SELF_TEST_TOL
        assert _rel_l2(got_cm[1], ref_m2) < HC_ops.SELF_TEST_TOL_FP8_MIXED
        assert _rel_l2(got_cm[2], ref_i2) < HC_ops.SELF_TEST_TOL_FP8_INJ


# ============================================================================================= TARGET 2: GDN d2h2/d2h3/d2p
def test_gdn_d2h3_config_names_and_pd_geometry(monkeypatch):
    """Verify `d2h2`, `d2h3a`, `d2h3`, `d2p` wire cleanly into config, B03 names, floor kernels, and `pd_geometry`."""
    mod = load_nki_module("gdn_layer_nki.py")
    for v in ("d2h2", "d2h3a", "d2h3", "d2p", "d2h4_dir", "d2h4_nop", "d2h4", "d2h4_stw",
              "d2h5_mb8", "d2h5_mb8_s1", "d2h5_mb8_pre", "d2h5_mb8_s1_early", "d2h6_mb4", "d2h6_mb4_s1"):
        assert v in mod.CORE_VARIANTS
        assert v in GL.G1_PREBUILD_VARIANTS
    for v in ("d2h2", "d2h3a", "d2h3", "d2p", "d2h4_stw"):
        assert v in mod.FLOOR_KERNELS
    for v in ("d2h2", "d2h3a", "d2h3", "d2h4_dir", "d2h4_nop", "d2h4", "d2h4_stw",
              "d2h5_mb8", "d2h5_mb8_s1", "d2h5_mb8_pre", "d2h5_mb8_s1_early", "d2h6_mb4", "d2h6_mb4_s1"):
        assert v in cfg_mod.GDN_G1_VARIANTS
        assert GL.ssm_layout(v) == "hkv"
        assert mod.CORE_VARIANTS[v][1] == "hkv"
    assert GL.ssm_layout("d2p") == "pkhv" and mod.CORE_VARIANTS["d2p"][1] == "pkhv"

    names = {
        mod.kernel_name("g1"),
        mod.kernel_name("d2h"),
        mod.kernel_name("d2h2"),
        mod.kernel_name("d2h3a"),
        mod.kernel_name("d2h3"),
        mod.kernel_name("d2p"),
        mod.kernel_name("d2h4_dir"),
        mod.kernel_name("d2h4_nop"),
        mod.kernel_name("d2h4"),
        mod.kernel_name("d2h4_stw"),
        mod.kernel_name("d2h5_mb8"),
        mod.kernel_name("d2h5_mb8_s1"),
        mod.kernel_name("d2h5_mb8_pre"),
        mod.kernel_name("d2h5_mb8_s1_early"),
        mod.kernel_name("d2h6_mb4"),
        mod.kernel_name("d2h6_mb4_s1"),
        mod.kernel_name("d2h6_mb4_s1", tag="g0"),
        mod.kernel_name("d2h6_mb4_s1", fp8_w=True),
        mod.kernel_name("d2h2", ablate="no_in_proj"),
        mod.kernel_name("d2h2", ablate="no_conv_recur"),
        mod.kernel_name("d2h2", ablate="no_out_proj"),
    }
    assert len(names) == 21

    monkeypatch.setenv(cfg_mod.GDN_G1_VARIANT_ENV, "d2h6_mb4_s1")
    monkeypatch.setenv(HC_ops.HC_VARIANT_ENV, "v3_st")
    res = pd_geometry.check("AGENTX_PD16_200M_B16_K3")
    assert res["status"] == "pass" and res["diff"] == [], res


def _run_gdn_chained_verifier(mod, w_host, dims, variant: str, B: int, L: int, ssm_dtype, fp8_w: bool, steps: int = 4):
    """Run `steps` chained MTP steps of real `gdn_layer_nki` kernel via LNC2 CPU verifier against torch + fp64 fold."""
    nprog = 2
    lay = mod.CORE_VARIANTS[variant][1]
    wkh = GL.prep_core_weights(w_host, dims, nprog, fp8_w=fp8_w)
    if fp8_w:
        _assert_no_trainium_exp15(wkh["g1_wi"])
        _assert_no_trainium_exp15(wkh["g1_wo"])
        qkvzba_dq, out_dq = DP.g1_classic_proj(wkh["g1_wi"], wkh["g1_wo"], dims, nprog,
                                               s_wi=wkh["g1_s_wi"], s_wo=wkh["g1_s_wo"])
        qkv_dq, z_dq, b_dq, a_dq = G.in_proj_parts(qkvzba_dq, dims.conv_dim, dims.hv, dims.dv)
        w_ref = dict(w_host, qkv=qkv_dq, z=z_dq, b=b_dq, a=a_dq, out=out_dq)
    else:
        w_ref = w_host
    wt = G.prepare_gdn_weights(w_ref, "cpu")
    wt_orig = G.prepare_gdn_weights(w_host, "cpu")

    kern = (mod.CORE_KERNELS_FP8 if fp8_w else mod.CORE_KERNELS)[variant]
    g = torch.Generator().manual_seed(4646 + 31 * B + L)
    S = 2 + B
    nreal = B - 1
    slots = torch.arange(1, B + 1)
    slots[B - 1] = 0
    rc = torch.zeros(S, dims.conv_dim, GL.NTAP, dtype=F32)
    rs = torch.zeros(S, dims.hv, GL.D, GL.D, dtype=ssm_dtype)
    cv, ss, pd = GL.new_core_pools(S, dims, L, "cpu", F32, nprog, ssm_dtype=ssm_dtype)

    def fresh(slot):
        c = torch.randn(dims.conv_dim, GL.NTAP, generator=g).bfloat16().to(F32)
        s = (torch.randn(dims.hv, GL.D, GL.D, generator=g) * 0.05).to(ssm_dtype)
        rc[slot], rs[slot] = c, s
        GL.set_slot(cv, ss, slot, c, s, dims, L, nprog, lay)

    for s_ in range(S):
        fresh(s_)
    pd.normal_(generator=g).mul_(0.1)
    acc_prev = torch.zeros(B, dtype=torch.long)
    keep = torch.ones(S, dtype=torch.bool)
    keep[slots] = False
    snap = [t.clone() for t in (cv, ss, pd)]
    real = [int(slots[b]) for b in range(nreal)]
    tol_fold = 5e-3 if ssm_dtype == BF16 else GL.TOL_FOLD
    tol_ssm = 8e-3 if ssm_dtype == BF16 else GL.TOL_SSM
    max_y_orig = 0.0

    for step in range(steps):
        if step == 2:
            fresh(real[0])
            acc_prev[0] = 0
        prev = [t.clone() for t in (cv, ss, pd)]
        x = torch.randn(B, L, dims.hidden, generator=g).bfloat16()
        yr, cc, sc = GL._ref_step(x, wt, rc, rs, slots, dims, L)
        yr_orig, _, _ = GL._ref_step(x, wt_orig, rc, rs, slots, dims, L)
        sl, crd, cwr, sel = GL.core_indices(slots, acc_prev, L, S)
        x2 = x.reshape(-1, dims.hidden).contiguous()
        if fp8_w:
            y = run_nki_lnc2(kern, x2, wkh["g1_wi"], wkh["g1_wo"], wkh["g1_s_wi"], wkh["g1_s_wo"],
                             cv, ss, pd, wkh["g1_conv_cm"], wkh["gdn_aux"], sl, crd, cwr, sel, nprog=nprog).float()
        else:
            y = run_nki_lnc2(kern, x2, wkh["g1_wi"], wkh["g1_wo"],
                             cv, ss, pd, wkh["g1_conv_cm"], wkh["gdn_aux"], sl, crd, cwr, sel, nprog=nprog).float()

        rel_y = _rel_l2(y[:nreal * L], yr[:nreal * L].float())
        max_y_orig = max(max_y_orig, _rel_l2(y[:nreal * L], yr_orig[:nreal * L].float()))
        rel_fold = max(_rel_l2(GL.ssm_hkv(ss[sl_], dims, lay, nprog),
                               GL.fold_state(prev[1][sl_], prev[2][sl_], int(acc_prev[b]), dims, L, nprog, lay))
                       for b, sl_ in enumerate(real))
        win_eq = all(torch.equal(GL.window_taps(cv, sl_, 0, dims, L, nprog),
                                 GL.window_taps(prev[0], sl_, int(acc_prev[b]), dims, L, nprog))
                     for b, sl_ in enumerate(real))
        rel_ssm = max(_rel_l2(GL.ssm_hkv(ss[sl_], dims, lay, nprog), rs[sl_]) for sl_ in real)
        rel_conv = max(_rel_l2(GL.window_taps(cv, sl_, 0, dims, L, nprog), rc[sl_]) for sl_ in real)
        untouched = all(torch.equal(a.reshape(S, -1)[keep], b_.reshape(S, -1)[keep])
                        for a, b_ in zip((cv, ss, pd), snap))
        assert bool(torch.isfinite(y[:nreal * L]).all())
        assert rel_y < GL.TOL_Y, f"{variant} step {step} rel_y={rel_y}"
        assert rel_fold < tol_fold, f"{variant} step {step} rel_fold={rel_fold}"
        assert win_eq, f"{variant} step {step} window_exact failed"
        assert rel_ssm < tol_ssm, f"{variant} step {step} rel_ssm={rel_ssm}"
        assert rel_conv < GL.TOL_Y, f"{variant} step {step} rel_conv={rel_conv}"
        assert untouched, f"{variant} step {step} untouched slots modified"

        acc = torch.tensor([GL.ACC_PATTERN[(step + b) % len(GL.ACC_PATTERN)] for b in range(B)]).clamp(1, L)
        for b, sl_ in enumerate(real):
            rc[sl_] = cc[b, acc[b] - 1]
            rs[sl_] = sc[b, acc[b] - 1]
        acc_prev = acc

    ef = max(_rel_l2(GL.fold_state(ss[sl_], pd[sl_], int(acc_prev[b]), dims, L, nprog, lay), rs[sl_])
             for b, sl_ in enumerate(real))
    cf = max(_rel_l2(GL.window_taps(cv, sl_, int(acc_prev[b]), dims, L, nprog), rc[sl_])
             for b, sl_ in enumerate(real))
    assert ef < tol_ssm and cf < GL.TOL_Y, (ef, cf)
    return max_y_orig


@pytest.mark.parametrize("variant,B,L,ssm_dtype", [
    ("d2h2", 16, 4, BF16),
    ("d2h5_mb8", 16, 4, BF16),
    ("d2h5_mb8_s1", 16, 4, BF16),
    ("d2h5_mb8_s1_early", 16, 4, BF16),
    ("d2h6_mb4", 16, 4, BF16),
    ("d2h6_mb4_s1", 16, 4, BF16),
    ("d2h6_mb4_s1", 12, 4, BF16),
    ("d2h6_mb4_s1", 8, 4, BF16),
    ("d2h6_mb4_s1", 8, 3, BF16),
    ("d2h6_mb4_s1", 8, 3, F32),
    ("d2p", 16, 4, BF16),
])
def test_gdn_d2h6_mb4_and_d2h5_chained_lnc2_verifier(variant, B, L, ssm_dtype):
    """Real `d2h2`, `d2h5_mb8*`, `d2h6_mb4`, `d2h6_mb4_s1` (B=16 4x4, B=12 3x4, B=8 2x4, L=3/4, BF16 & F32 SSM)
    verified over 4 chained MTP steps via LNC2 CPU verifier against torch + fp64 fold."""
    mod = load_nki_module("gdn_layer_nki.py")
    w_host, dims = _synth_gdn_rank_weights(H=512, hk=4, hv=12, seed=500 + B * 7 + L)
    _run_gdn_chained_verifier(mod, w_host, dims, variant, B=B, L=L, ssm_dtype=ssm_dtype, fp8_w=False, steps=4)


def test_gdn_d2h6_mb4_kh_gt_ring_parity_floors_and_all_ablations():
    """Exercise full H=2560 (KH=20 > IN_RING=8) on `d2h2`, `d2h5_mb8`, `d2h5_mb8_s1_early`, `d2h6_mb4`, `d2h6_mb4_s1`:
      1. `d2h5_mb8` & `d2h6_mb4` are 100% BIT-FOR-BIT identical to `d2h2` across `y` and ALL 3 pools!
      2. `d2h5_mb8_s1_early` & `d2h6_mb4_s1` are bit-identical to `d2h5_mb8_s1` and `< 2e-3` vs `d2h2`!
      3. `FLOOR_KERNELS["d2h4_stw"]` passes full sink & write-back parity.
      4. Ablations (`d2h2` x 6 + `d2h5_mb8_s1_early`/`d2h6_mb4`/`d2h6_mb4_s1` `:no_ssm_dma`) execute cleanly."""
    mod = load_nki_module("gdn_layer_nki.py")
    w_host, dims = _synth_gdn_rank_weights(H=2560, hk=4, hv=12, seed=777)
    wkh = GL.prep_core_weights(w_host, dims, nprog=2, fp8_w=False)
    B, L = 16, 4
    S = 2 + B
    g = torch.Generator().manual_seed(778)
    cv, ss, pd = GL.new_core_pools(S, dims, L, "cpu", F32, 2, ssm_dtype=BF16)
    cv.copy_(torch.randn(cv.shape, generator=g).bfloat16().float())
    ss.copy_((torch.randn(ss.shape, generator=g) * 0.05).bfloat16())
    pd.normal_(generator=g).mul_(0.1)
    PW = GL.pend_width(dims, L, 2)
    pv = pd.view(S, 2, 128, PW)
    pv[:, :, :, (2 + 6) * L:] = (pv[:, :, 0:1, (2 + 6) * L:].abs() * 0.3 + 0.6).expand(-1, -1, 128, -1)
    slots = torch.arange(1, B + 1)
    slots[B - 1] = 0
    acc = torch.tensor([(1 + b) % (L + 1) for b in range(B)])
    sl, crd, cwr, sel = GL.core_indices(slots, acc, L, S)
    x = torch.randn(B * L, dims.hidden, generator=g).bfloat16()

    outs = {}
    for var in ("d2h2", "d2h5_mb8", "d2h5_mb8_s1", "d2h5_mb8_s1_early", "d2h6_mb4", "d2h6_mb4_s1"):
        cv_i, ss_i, pd_i = cv.clone(), ss.clone(), pd.clone()
        y_i = run_nki_lnc2(mod.CORE_KERNELS[var], x, wkh["g1_wi"], wkh["g1_wo"],
                           cv_i, ss_i, pd_i, wkh["g1_conv_cm"], wkh["gdn_aux"], sl, crd, cwr, sel, nprog=2)
        outs[var] = (y_i, cv_i, ss_i, pd_i)

    # d2h5_mb8 and d2h6_mb4 are 100% BIT-FOR-BIT IDENTICAL to d2h2 across y and ALL 3 pools!
    y0, cv0, ss0, pd0 = outs["d2h2"]
    for var in ("d2h5_mb8", "d2h6_mb4"):
        yv, cvv, ssv, pdv = outs[var]
        assert torch.equal(y0.view(torch.int16), yv.view(torch.int16)), f"{var} y mismatch vs d2h2"
        assert torch.equal(ss0.view(torch.int16), ssv.view(torch.int16)), f"{var} ssm mismatch vs d2h2"
        assert torch.equal(cv0.view(torch.int32), cvv.view(torch.int32)), f"{var} conv mismatch vs d2h2"
        assert torch.equal(pd0.view(torch.int32), pdv.view(torch.int32)), f"{var} pend mismatch vs d2h2"

    # d2h5_mb8_s1, d2h5_mb8_s1_early, and d2h6_mb4_s1 are bit-identical to each other and tight (< 2e-3) vs d2h2!
    y5, cv5, ss5, pd5 = outs["d2h5_mb8_s1"]
    for var in ("d2h5_mb8_s1_early", "d2h6_mb4_s1"):
        yv, cvv, ssv, pdv = outs[var]
        assert torch.equal(y5.view(torch.int16), yv.view(torch.int16)), f"{var} y mismatch vs d2h5_mb8_s1"
        assert torch.equal(ss5.view(torch.int16), ssv.view(torch.int16)), f"{var} ssm mismatch vs d2h5_mb8_s1"
        assert torch.equal(cv5.view(torch.int32), cvv.view(torch.int32)), f"{var} conv mismatch vs d2h5_mb8_s1"
        assert torch.equal(pd5.view(torch.int32), pdv.view(torch.int32)), f"{var} pend mismatch vs d2h5_mb8_s1"
    assert _rel_l2(y5, y0) < 2e-3 and _rel_l2(ss5, ss0) < 2e-3
    assert torch.equal(cv0.view(torch.int32), cv5.view(torch.int32))

    # DMA floor check for d2h4_stw
    cv_f, ss_f, pd_f = cv.clone(), ss.clone(), pd.clone()
    out_f = run_nki_lnc2(mod.FLOOR_KERNELS["d2h4_stw"], x, wkh["g1_wi"], wkh["g1_wo"],
                         cv_f, ss_f, pd_f, wkh["g1_conv_cm"], wkh["gdn_aux"], sl, crd, cwr, sel, nprog=2)
    assert bool(torch.isfinite(out_f.float()).all())
    assert torch.equal(ss_f.view(torch.int16), ss.view(torch.int16))
    assert torch.equal(pd_f.view(torch.int32), pd.view(torch.int32))

    # GDN ablation kernels execute cleanly on d2h2 + d2h5_mb8_s1_early / d2h6_mb4 / d2h6_mb4_s1 :no_ssm_dma
    ab_cases = [("d2h2", a) for a in mod.GDN_ABLATES] + [
        ("d2h5_mb8_s1_early", "no_ssm_dma"),
        ("d2h6_mb4", "no_ssm_dma"),
        ("d2h6_mb4_s1", "no_ssm_dma"),
    ]
    for var, ab in ab_cases:
        cv_a, ss_a, pd_a = cv.clone(), ss.clone(), pd.clone()
        y_a = run_nki_lnc2(mod.ABLATE_KERNELS[(var, ab)], x, wkh["g1_wi"], wkh["g1_wo"],
                           cv_a, ss_a, pd_a, wkh["g1_conv_cm"], wkh["gdn_aux"], sl, crd, cwr, sel, nprog=2)
        assert bool(torch.isfinite(y_a.float()).all()), (var, ab)


def test_gdn_d2h3_fp8_weights_roundtrip_and_lnc2_verifier(monkeypatch):
    """Verify opt-in FP8 `g1_wi`/`g1_wo` round-trip under `g1_drop_classic` and LNC2 execution on `d2h3`."""
    mod = load_nki_module("gdn_layer_nki.py")
    w_host, dims = _synth_gdn_rank_weights(H=512, hk=4, hv=12, seed=910)
    monkeypatch.setenv(GL.GDN_FP8_W_ENV, "1")
    w_f8 = GL.prep_core_weights(w_host, dims, nprog=2)
    _assert_no_trainium_exp15(w_f8["g1_wi"])
    _assert_no_trainium_exp15(w_f8["g1_wo"])

    dev_dict = dict(G.prepare_gdn_weights(w_host, "cpu"), **w_f8)
    DP.g1_drop_classic(dev_dict)
    rebuilt = DP.g1_classic(dev_dict, dims)
    orig_qkvzba = torch.cat([w_host["qkv"], w_host["z"], w_host["b"], w_host["a"]], 0)
    assert _rel_l2(rebuilt["qkvzba"], orig_qkvzba) < 4e-2
    assert _rel_l2(rebuilt["out"], w_host["out"]) < 4e-2

    max_y_orig = _run_gdn_chained_verifier(mod, w_host, dims, "d2h3", B=16, L=4, ssm_dtype=BF16, fp8_w=True, steps=2)
    assert max_y_orig < 6e-2
