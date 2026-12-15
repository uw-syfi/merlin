"""1-LNC2-core silicon verification + pure `rt.device_bench` A/B for K_F `_select` V4 ladder and K_S' V4.

Runs on 1 logical NeuronCore (LNC=2, `NEURON_RT_VISIBLE_CORES=0`):
  S1 (Bit-Exact Gate, before any timing):
    - K_S' V4 (`fori`, `flat`, `fori_force_gid`, `uncomp_fori`, `uncomp_flat`) == K_S' V3 bit-for-bit on:
        R=64 normal (131k) + D1==D2 determinism, R=64 asym_lnc2 (prog 0 tie-free / prog 1 1024-way tie, B08!),
        R=64 C=262144 max gid=65535 + pos%4 in {0..3}, R=16, R=30 (odd RP=15), R=96 (2-chunk).
    - K_F V4 ladder (`sa`, `sab`, `sabc`, `sabcd_768`, `sabcd_640` + L=1 `sabcd_768/640`) == K_F V2.1 bit-for-bit on:
        Full K_F L=4 R=64 C=131072 FP8 comp (+ D1==D2 determinism), L=1 R=16 C=131072 FP8, L=4 R=64 C=262144 FP8;
        Standalone `_select` ties (`cge <= 600` zero-fallback probe ok==1) + `-0.0` / bf16-subnormal guard check.
  Timing (`rt.device_bench`, both `k1` and `k4` in-block `(k4 - k1) / 3` using runtime-zero DCE guard):
    - K_S' V3 vs V4 (`uncomp_fori`, `uncomp_flat`, `fori`, `flat`, `fori_force_gid`) at R=64, R=16, R=96.
    - Standalone `_select` V2.1 vs V4 ladder at R=64 C=131072.
    - Full K_F (`_scores + _select`, FP8 comp) V2.1 vs V4 ladder at R=64 L=4 & R=16 L=1 (C=131072, optional --c262).
    - Exact `12 x R=64 + 3 x R=16` ms/step savings report.

Usage:
    NEURON_RT_VISIBLE_CORES=0 NEURON_LOGICAL_NC_CONFIG=2 NEURON_RT_ENABLE_DGE_NOTIFICATIONS=0 \
      python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_kf_ks_v4 [--iters 25] [--c262]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FP
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd_nki as KF
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    a, b = a.detach().cpu(), b.detach().cpu()
    if a.dtype == torch.float32:
        return torch.equal(a.view(torch.int32), b.view(torch.int32))
    if a.dtype == torch.bfloat16:
        return torch.equal(a.view(torch.int16), b.view(torch.int16))
    return torch.equal(a, b)


def _wrap_all():
    """Wrap every V2.1 / V3 / V4 entry once with unique B03 qualnames before any rt.compile call."""
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    tag = FP.source_hash()
    names = [
        # K_F baselines + V4 ladder + shipped nosb_640 / sad_640 / nosb_576
        "qsa_dec_front_l4", "qsa_dec_front_l4_dbg", "qsa_dec_front_l1", "qsa_dec_front_l1_dbg", "qsa_dec_front_sel",
        "qsa_dec_front_l4_v4_sa", "qsa_dec_front_l4_v4_sab", "qsa_dec_front_l4_v4_sabc",
        "qsa_dec_front_l4_v4_sabcd_768", "qsa_dec_front_l4_v4_sabcd_640",
        "qsa_dec_front_l4_v4_nosb_640", "qsa_dec_front_l4_v4_sad_640", "qsa_dec_front_l4_v4_nosb_576",
        "qsa_dec_front_l1_v4_sabcd_768", "qsa_dec_front_l1_v4_sabcd_640",
        "qsa_dec_front_l1_v4_nosb_640", "qsa_dec_front_l1_v4_sad_640", "qsa_dec_front_l1_v4_nosb_576",
        "qsa_dec_front_sel_v4_sa", "qsa_dec_front_sel_v4_sab", "qsa_dec_front_sel_v4_sabc",
        "qsa_dec_front_sel_v4_sabcd_768", "qsa_dec_front_sel_v4_sabcd_640",
        "qsa_dec_front_sel_v4_nosb_640", "qsa_dec_front_sel_v4_sad_640", "qsa_dec_front_sel_v4_nosb_576",
        "qsa_dec_front_sel_v4_sabcd_768_probe", "qsa_dec_front_sel_v4_sabcd_640_probe",
        "qsa_dec_front_sel_v4_nosb_640_probe", "qsa_dec_front_sel_v4_nosb_576_probe",
        # K_S baselines + V4 variants
        "qsa_dec_count_emit", "qsa_dec_count_emit_compact", "qsa_dec_count_emit_compact_force_gid",
        "qsa_dec_count_emit_v4_fori", "qsa_dec_count_emit_v4_flat", "qsa_dec_count_emit_v4_fori_force_gid",
        "qsa_dec_count_emit_v4_uncomp_fori", "qsa_dec_count_emit_v4_uncomp_flat",
    ]
    out = {}
    for nm in names:
        fn = getattr(KF, nm)
        fn.__qualname__ = f"{nm}_{tag}"
        out[nm] = wrap_nki(nki.jit(fn))
    return out


def _make_ks_inputs(R: int, C: int, *, mode: str, seed: int, shard: int = 1):
    NL, K = C // 8, SH.K_SEL
    g = torch.Generator().manual_seed(seed)
    vals = [torch.randn(R, K, generator=g) * 4.0 for _ in (0, 1)]
    ids = [torch.stack([torch.randperm(NL, generator=g)[:K] for _ in range(R)]).to(torch.int32) for _ in (0, 1)]
    if mode == "asym_ties":
        r_p1 = R // 2
        vals[0][0] = torch.linspace(-1e29, -1e20, K, dtype=torch.float32)
        vals[1][0] = torch.linspace(-5e28, -2e20, K, dtype=torch.float32)
        vals[0][1] = torch.full((K,), Q._NEG, dtype=torch.float32)
        vals[1][1] = torch.full((K,), Q._NEG, dtype=torch.float32)
        vals[0][r_p1] = torch.full((K,), 1.25, dtype=torch.float32)
        vals[1][r_p1] = torch.full((K,), 1.25, dtype=torch.float32)
        vals[0][r_p1 + 1] = torch.full((K,), -0.0, dtype=torch.float32)
        vals[1][r_p1 + 1] = torch.full((K,), +0.0, dtype=torch.float32)
        vals[0][r_p1 + 2] = torch.cat([torch.full((200,), 3.0), torch.full((200,), -2.5), torch.full((112,), -9.0)])
        vals[1][r_p1 + 2] = torch.cat([torch.full((100,), 3.0), torch.full((300,), -2.5), torch.full((112,), -9.0)])
    elif mode == "max_gid":
        ids[0][0, 0] = NL - 1
        ids[1][0, 0] = NL - 1
    cands = [torch.stack([vals[s], FP.lgid_of(ids[s], s)], 0) for s in (0, 1)]
    allc = torch.cat(cands, 0)
    pos = torch.randint(0, C, (R,), generator=g, dtype=torch.int32)
    pos[0] = 0
    for j in range(min(4, R)):
        pos[j] = 100 + j
    if mode == "max_gid" and R >= 8:
        pos[7] = C - 1
    gid = SH.gid_table(max(NL, 32768), shard)
    return cands[shard], allc, pos, gid


def _make_kf_inputs(R: int, L: int, C: int, comp_dev: torch.Tensor, *, seed: int, shard: int = 1,
                    cls=("gauss", "ties", "zero", "few", "pos0", "last", "pad", "gauss")):
    nblk = comp_dev.shape[0]
    q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=seed, cls=cls)
    NL = lbt.shape[1] * SH.GPB
    gid = SH.gid_table(max(NL, 32768), shard)
    dev = comp_dev.device
    return (q.contiguous().to(dev), comp_dev, lbt.to(torch.int32).to(dev), gid.to(dev), pos.to(torch.int32).to(dev))


def _make_kf_serving_inputs(R: int, L: int, C: int, comp_dev: torch.Tensor, *, seed: int, shard: int = 1):
    """Realistic tie-free deep-context serving batch (100% distinct blocks per sequence, zero block-5 / repeated
    `"last"` blocks) so every row stays on the 0-fallback fast path (`ok == 1.0` for both K2=768 and K2=640)."""
    nblk = comp_dev.shape[0]
    NLB = C // SH.TOK_PER_SB
    nseq = R // L
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(R, Q.IDX_HEADS, Q.IDX_DIM, generator=g).to(torch.bfloat16)
    lbt = torch.empty(R, NLB, dtype=torch.int32)
    pos = torch.empty(R, dtype=torch.int32)
    for b in range(nseq):
        # Distinct non-zero blocks >= 6 (never zero-block 5, never repeated nblk-1 from `"last"`)
        row = (torch.randperm(nblk - 6, generator=g)[:NLB] + 6).to(torch.int32)
        p0 = C - 64 - (b % 8) * 16
        for j in range(L):
            lbt[b * L + j] = row
            pos[b * L + j] = p0 + j
    NL = NLB * SH.GPB
    gid = SH.gid_table(max(NL, 32768), shard)
    dev = comp_dev.device
    return (q.contiguous().to(dev), comp_dev, lbt.to(dev), gid.to(dev), pos.to(dev))


def _time_k1_k4(dev, fn_k1, fn_k4, args_k1, args_k4, iters: int, warm: int) -> dict:
    r1 = rt.device_bench(fn_k1, *args_k1, iters=iters, warm=warm)
    shutil.rmtree(r1["prof_dir"], ignore_errors=True)
    r4 = rt.device_bench(fn_k4, *args_k4, iters=iters, warm=warm)
    shutil.rmtree(r4["prof_dir"], ignore_errors=True)
    k1_us = r1["total_median_ms"] * 1e3
    k4_us = r4["total_median_ms"] * 1e3
    inblk_us = (k4_us - k1_us) / 3.0
    return dict(k1_us=round(k1_us, 2), k4_us=round(k4_us, 2), inblk_us=round(inblk_us, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--c262", action="store_true", help="also time C=262144 for K_F V2.1 vs V4 winners")
    ap.add_argument("--quick-ship", action="store_true",
                    help="fast ~90s ship gate: S1 bit-exact + ok==100%% timing for V2.1 vs nosb_640/sad_640/nosb_576")
    ap.add_argument("--skip-s1", action="store_true", help="skip S1 accuracy gate (for fast timing re-runs)")
    ap.add_argument("--skip-ks", action="store_true", help="skip Timing 1 (K_S' V3 vs V4)")
    ap.add_argument("--nblk", type=int, default=32770)
    args = ap.parse_args()
    if args.quick_ship:
        args.c262 = True
        args.skip_ks = True

    t_start = time.time()
    SH.configure(2, sink=True)
    dev = rt.device(0)
    K = _wrap_all()
    rt_zero_i = torch.zeros(1, dtype=torch.int32, device=dev)
    rt_zero_f = torch.zeros(1, dtype=torch.float32, device=dev)

    # Allocate realistic FP8 comp_pool once on device
    g_pool = torch.Generator().manual_seed(42)
    comp_cpu = (torch.randn(args.nblk, 8, 128, generator=g_pool) * 0.5).clamp(-200.0, 200.0).to(torch.float8_e4m3fn)
    comp_cpu[5] = 0
    comp_dev = comp_cpu.to(dev)

    # Helper compilers (1-call & 4-call chained via runtime-zero to defeat constant-fold DCE)
    def compile_ks(nm):
        kern = K[nm]
        c1 = rt.compile(lambda ca, allc, pos, gid: kern[2](ca, allc, pos, gid))

        def _k4(ca, allc, pos, gid, z_i):
            g0, v0 = kern[2](ca, allc, pos, gid)
            p1 = pos + g0.reshape(-1)[:1] * z_i
            g1, v1 = kern[2](ca, allc, p1, gid)
            p2 = pos + g1.reshape(-1)[:1] * z_i
            g2, v2 = kern[2](ca, allc, p2, gid)
            p3 = pos + g2.reshape(-1)[:1] * z_i
            return kern[2](ca, allc, p3, gid)

        return c1, rt.compile(_k4)

    def compile_kf(nm):
        kern = K[nm]
        c1 = rt.compile(lambda q, comp, lbt, gid, pos: kern[2](q, comp, lbt, gid, pos))

        def _k4(q, comp, lbt, gid, pos, z_i):
            o0 = kern[2](q, comp, lbt, gid, pos)
            p1 = pos + o0.reshape(-1)[:1].to(torch.int32) * z_i
            o1 = kern[2](q, comp, lbt, gid, p1)
            p2 = pos + o1.reshape(-1)[:1].to(torch.int32) * z_i
            o2 = kern[2](q, comp, lbt, gid, p2)
            p3 = pos + o2.reshape(-1)[:1].to(torch.int32) * z_i
            return kern[2](q, comp, lbt, gid, p3)

        return c1, rt.compile(_k4)

    def compile_sel(nm):
        kern = K[nm]
        c1 = rt.compile(lambda m, gid: kern[2](m, gid))

        def _k4(m, gid, z_f):
            o0 = kern[2](m, gid)
            g1 = gid + o0.reshape(-1)[:1] * z_f
            o1 = kern[2](m, g1)
            g2 = gid + o1.reshape(-1)[:1] * z_f
            o2 = kern[2](m, g2)
            g3 = gid + o2.reshape(-1)[:1] * z_f
            return kern[2](m, g3)

        return c1, rt.compile(_k4)

    ks_fns = {nm: compile_ks(nm) for nm in (
        "qsa_dec_count_emit", "qsa_dec_count_emit_compact",
        "qsa_dec_count_emit_v4_uncomp_fori", "qsa_dec_count_emit_v4_uncomp_flat",
        "qsa_dec_count_emit_v4_fori", "qsa_dec_count_emit_v4_flat", "qsa_dec_count_emit_v4_fori_force_gid",
    )}
    if args.quick_ship:
        kf_l4_names = ("qsa_dec_front_l4", "qsa_dec_front_l4_v4_nosb_640", "qsa_dec_front_l4_v4_sad_640",
                       "qsa_dec_front_l4_v4_nosb_576")
        kf_l1_names = ("qsa_dec_front_l1", "qsa_dec_front_l1_v4_nosb_640", "qsa_dec_front_l1_v4_sad_640",
                       "qsa_dec_front_l1_v4_nosb_576")
        sel_names = ("qsa_dec_front_sel", "qsa_dec_front_sel_v4_nosb_640", "qsa_dec_front_sel_v4_sad_640",
                     "qsa_dec_front_sel_v4_nosb_576")
        probe_fns = {
            "640": rt.compile(lambda m, gid: K["qsa_dec_front_sel_v4_nosb_640_probe"][2](m, gid)),
            "576": rt.compile(lambda m, gid: K["qsa_dec_front_sel_v4_nosb_576_probe"][2](m, gid)),
        }
    else:
        kf_l4_names = (
            "qsa_dec_front_l4", "qsa_dec_front_l4_v4_sa", "qsa_dec_front_l4_v4_sab",
            "qsa_dec_front_l4_v4_sabc", "qsa_dec_front_l4_v4_sabcd_768", "qsa_dec_front_l4_v4_sabcd_640",
            "qsa_dec_front_l4_v4_nosb_640", "qsa_dec_front_l4_v4_sad_640", "qsa_dec_front_l4_v4_nosb_576",
        )
        kf_l1_names = ("qsa_dec_front_l1", "qsa_dec_front_l1_v4_sabcd_768", "qsa_dec_front_l1_v4_sabcd_640",
                       "qsa_dec_front_l1_v4_nosb_640", "qsa_dec_front_l1_v4_sad_640", "qsa_dec_front_l1_v4_nosb_576")
        sel_names = (
            "qsa_dec_front_sel", "qsa_dec_front_sel_v4_sa", "qsa_dec_front_sel_v4_sab",
            "qsa_dec_front_sel_v4_sabc", "qsa_dec_front_sel_v4_sabcd_768", "qsa_dec_front_sel_v4_sabcd_640",
            "qsa_dec_front_sel_v4_nosb_640", "qsa_dec_front_sel_v4_sad_640", "qsa_dec_front_sel_v4_nosb_576",
        )
        probe_fns = {
            "768": rt.compile(lambda m, gid: K["qsa_dec_front_sel_v4_sabcd_768_probe"][2](m, gid)),
            "640": rt.compile(lambda m, gid: K["qsa_dec_front_sel_v4_nosb_640_probe"][2](m, gid)),
            "576": rt.compile(lambda m, gid: K["qsa_dec_front_sel_v4_nosb_576_probe"][2](m, gid)),
        }
    kf_fns = {nm: compile_kf(nm) for nm in kf_l4_names + kf_l1_names}
    sel_fns = {nm: compile_sel(nm) for nm in sel_names}
    kf_l4_dbg = rt.compile(lambda q, comp, lbt, gid, pos: K["qsa_dec_front_l4_dbg"][2](q, comp, lbt, gid, pos))
    kf_l1_dbg = rt.compile(lambda q, comp, lbt, gid, pos: K["qsa_dec_front_l1_dbg"][2](q, comp, lbt, gid, pos))

    # ================================================================================= S1: Bit-Exact Silicon Gate
    if not args.skip_s1:
        print("=== S1: Bit-Exact Silicon Verification ===")
        # 1) K_S' V4 vs K_S' V3 (skipped under --quick-ship since j482 already proved 100% bit-exact)
        if not args.quick_ship:
            for R, C, mode in (
                (64, 131072, "normal"),
                (64, 131072, "asym_ties"),
                (64, 262144, "max_gid"),
                (16, 131072, "normal"),
                (30, 131072, "normal"),
                (96, 131072, "asym_ties"),
            ):
                ca, allc, pos, gid = [t.to(dev) for t in _make_ks_inputs(R, C, mode=mode, seed=500 + R + (C // 1024))]
                g_u3, v_u3 = ks_fns["qsa_dec_count_emit"][0](ca, allc, pos, gid)
                g_c3, v_c3 = ks_fns["qsa_dec_count_emit_compact"][0](ca, allc, pos, gid)
                for nm, (rg, rv) in (
                    ("qsa_dec_count_emit_v4_uncomp_fori", (g_u3, v_u3)),
                    ("qsa_dec_count_emit_v4_uncomp_flat", (g_u3, v_u3)),
                    ("qsa_dec_count_emit_v4_fori", (g_c3, v_c3)),
                    ("qsa_dec_count_emit_v4_flat", (g_c3, v_c3)),
                    ("qsa_dec_count_emit_v4_fori_force_gid", (g_c3, v_c3)),
                ):
                    g1, v1 = ks_fns[nm][0](ca, allc, pos, gid)
                    assert _bits_equal(g1, rg) and _bits_equal(v1, rv), f"K_S mismatch: {nm} R={R} C={C} mode={mode}"
                    if R == 64 and mode == "normal":
                        g2, v2 = ks_fns[nm][0](ca, allc, pos, gid)
                        assert _bits_equal(g1, g2) and _bits_equal(v1, v2), f"D1!=D2 determinism fail: {nm}"
                print(f"  [PASS] K_S V4 bit-exact vs V3: R={R:2d} C={C:6d} mode={mode}")

        # 2) Full K_F L=4 R=64 & L=1 R=16 (C=131072 FP8) + C=262144 FP8 (all edge classes incl. ties/zero/few/pad!)
        kf64_131 = _make_kf_inputs(64, 4, 131072, comp_dev, seed=601)
        ref64, masked64_dev = kf_l4_dbg(*kf64_131)
        ref64_cpu = ref64.detach().cpu()
        for nm in kf_l4_names[1:]:
            got = kf_fns[nm][0](*kf64_131)
            got_cpu = got.detach().cpu()
            assert FP.cand_set_bad(got_cpu, ref64_cpu[0], ref64_cpu[1]) == (None, None), f"K_F L4 mismatch: {nm}"
            got2 = kf_fns[nm][0](*kf64_131).detach().cpu()
            assert _bits_equal(got_cpu, got2), f"K_F L4 D1!=D2 fail: {nm}"
        print(f"  [PASS] Full K_F L=4 R=64 C=131072 FP8 ({len(kf_l4_names) - 1} arms + D1==D2) bit-exact vs V2.1")

        # Standalone `_select` at R=64 C=131072 on the real masked64_dev
        gid64_dev = kf64_131[3]
        ref_sel = sel_fns["qsa_dec_front_sel"][0](masked64_dev, gid64_dev).detach().cpu()
        assert FP.cand_set_bad(ref_sel, ref64_cpu[0], ref64_cpu[1]) == (None, None)
        for nm in sel_names[1:]:
            got = sel_fns[nm][0](masked64_dev, gid64_dev).detach().cpu()
            assert FP.cand_set_bad(got, ref_sel[0], ref_sel[1]) == (None, None), f"sel mismatch: {nm}"
        print(f"  [PASS] Standalone _select R=64 C=131072 ({len(sel_names) - 1} arms) bit-exact vs V2.1")

        kf16_131 = _make_kf_inputs(16, 1, 131072, comp_dev, seed=602)
        ref16 = kf_fns["qsa_dec_front_l1"][0](*kf16_131).detach().cpu()
        for nm in kf_l1_names[1:]:
            got = kf_fns[nm][0](*kf16_131).detach().cpu()
            assert FP.cand_set_bad(got, ref16[0], ref16[1]) == (None, None), f"K_F L1 mismatch: {nm}"
        print(f"  [PASS] Full K_F L=1 R=16 C=131072 FP8 ({len(kf_l1_names) - 1} arms) bit-exact vs V2.1")

        kf64_262 = _make_kf_inputs(64, 4, 262144, comp_dev, seed=603)
        ref64_262 = kf_fns["qsa_dec_front_l4"][0](*kf64_262).detach().cpu()
        c262_s1 = ("qsa_dec_front_l4_v4_nosb_640", "qsa_dec_front_l4_v4_sad_640", "qsa_dec_front_l4_v4_nosb_576")
        for nm in c262_s1:
            got = kf_fns[nm][0](*kf64_262).detach().cpu()
            assert FP.cand_set_bad(got, ref64_262[0], ref64_262[1]) == (None, None), f"K_F 262k mismatch: {nm}"
        print("  [PASS] Full K_F L=4 R=64 C=262144 FP8 (nosb_640/sad_640/nosb_576) bit-exact vs V2.1")

        # 3) Explicit ties (cge <= 600, ok==1 on 640) + S-C subnormal / -0.0 guard silicon verification!
        R_t, NL_t, shard_t = 16, 2048, 1
        gt = torch.Generator().manual_seed(323)
        xt = torch.linspace(-2.0, -1.0, NL_t, dtype=torch.float32).unsqueeze(0).expand(R_t, NL_t).clone()
        for r, (na, nt, tv) in enumerate(((511, 2, 5.0), (500, 20, 5.0), (460, 100, 5.0), (400, 200, 5.0),
                                          (511, 50, -0.5))):
            perm = torch.randperm(NL_t, generator=gt)
            xt[r, perm[:na]] = 10.0 + torch.linspace(0.01, 5.0, na)
            xt[r, perm[na:na + nt]] = tv
        gid_t = SH.gid_table(NL_t, shard_t).to(dev)
        xt_dev = xt.to(dev)
        ref_t = sel_fns["qsa_dec_front_sel"][0](xt_dev, gid_t).detach().cpu()
        x_sub = torch.linspace(-2.0, -0.5, NL_t, dtype=torch.float32).unsqueeze(0).expand(R_t, NL_t).clone()
        x_sub[2, 17] = torch.tensor(-0.0, dtype=torch.float32)
        x_sub[10, 33] = torch.tensor(0x00010000, dtype=torch.int32).view(torch.float32)
        x_sub_dev = x_sub.to(dev)
        ref_sub = sel_fns["qsa_dec_front_sel"][0](x_sub_dev, gid_t).detach().cpu()
        ct640, ok640 = probe_fns["640"](xt_dev, gid_t)
        assert bool((ok640.detach().cpu() == 1.0).all()), "ties probe ok!=1 for nosb_640"
        assert FP.cand_set_bad(ct640.detach().cpu(), ref_t[0], ref_t[1]) == (None, None)
        for tag in ("640", "576"):
            _, ok_s = probe_fns[tag](x_sub_dev, gid_t)
            ok_s_cpu = ok_s.detach().cpu().flatten()
            assert float(ok_s_cpu[2]) == 0.0 and float(ok_s_cpu[10]) == 0.0, f"subnormal guard missed k2={tag}: {ok_s_cpu}"
            assert bool((ok_s_cpu[[r for r in range(R_t) if r not in (2, 10)]] == 1.0).all())
            for x_in, x_ref, lbl in ((xt_dev, ref_t, "ties"), (x_sub_dev, ref_sub, "subnormal")):
                cs = sel_fns[f"qsa_dec_front_sel_v4_nosb_{tag}"][0](x_in, gid_t).detach().cpu()
                assert FP.cand_set_bad(cs, x_ref[0], x_ref[1]) == (None, None), f"{lbl} mismatch nosb_{tag}"
        print("  [PASS] Silicon ties (cge<=600 ok==1 @ 640) + S-C -0.0/subnormal guard & fallback bit-exact (640 & 576)")

    # ================================================================================= Timing (`rt.device_bench`)
    # 100% distinct blocks per sequence (zero block-5 / zero repeated `"last"` blocks) so every row stays on the
    # 0-fallback fast path (`ok == 1.0` asserted for k2=640 across every timed batch!).
    kf64_131_t = _make_kf_serving_inputs(64, 4, 131072, comp_dev, seed=701)
    _, masked64_t_dev = kf_l4_dbg(*kf64_131_t)
    gid64_t_dev = kf64_131_t[3]
    kf16_131_t = _make_kf_serving_inputs(16, 1, 131072, comp_dev, seed=702)
    _, masked16_t_dev = kf_l1_dbg(*kf16_131_t)
    kf64_262_t = _make_kf_serving_inputs(64, 4, 262144, comp_dev, seed=703) if args.c262 else None
    masked64_262_dev = kf_l4_dbg(*kf64_262_t)[1] if kf64_262_t is not None else None
    for label, m_dev, g_dev in (
        [("R=64 C=131k", masked64_t_dev, gid64_t_dev), ("R=16 C=131k", masked16_t_dev, kf16_131_t[3])]
        + ([("R=64 C=262k", masked64_262_dev, kf64_262_t[3])] if masked64_262_dev is not None else [])
    ):
        for tag in probe_fns:
            _, ok_srv = probe_fns[tag](m_dev, g_dev)
            ok_cpu = ok_srv.detach().cpu().flatten()
            n_ok = int((ok_cpu == 1.0).sum())
            print(f"  [Timing batch probe] {label} k2={tag}: ok={n_ok}/{ok_cpu.numel()}", flush=True)
            if tag in ("768", "640"):
                assert n_ok == ok_cpu.numel(), f"timing batch {label} k2={tag} triggered fallback ({n_ok}/{ok_cpu.numel()})!"

    results = {"ks": {}, "sel": {}, "kf_l4_131k": {}, "kf_l1_131k": {}, "kf_l4_262k": {}}

    if not args.skip_ks:
        print("\n=== Timing 1: K_S' V3 vs V4 (`rt.device_bench`, k1 & in-block `(k4-k1)/3`) ===")
        ks_bench_order = (
            "qsa_dec_count_emit", "qsa_dec_count_emit_compact",
            "qsa_dec_count_emit_v4_uncomp_fori", "qsa_dec_count_emit_v4_uncomp_flat",
            "qsa_dec_count_emit_v4_fori", "qsa_dec_count_emit_v4_flat", "qsa_dec_count_emit_v4_fori_force_gid",
        )
        for R in (64, 16, 96):
            ca, allc, pos, gid = [t.to(dev) for t in _make_ks_inputs(R, 131072, mode="normal", seed=800 + R)]
            results["ks"][f"R{R}"] = {}
            base_inblk = None
            for nm in ks_bench_order:
                t = _time_k1_k4(dev, ks_fns[nm][0], ks_fns[nm][1], (ca, allc, pos, gid),
                                (ca, allc, pos, gid, rt_zero_i), args.iters, args.warm)
                results["ks"][f"R{R}"][nm] = t
                if nm == "qsa_dec_count_emit_compact":
                    base_inblk = t["inblk_us"]
                delta = "" if base_inblk is None else f"  ({t['inblk_us'] - base_inblk:+.1f} us vs V3_c)"
                print(f"  R={R:2d}  {nm:38s}  inblk={t['inblk_us']:6.2f} us  k1={t['k1_us']:6.2f} us{delta}")

    print("\n=== Timing 2: Standalone `_select` V2.1 vs V4 (R=64, C=131072, ok==64/64) ===")
    sel_base = None
    for nm in sel_names:
        t = _time_k1_k4(dev, sel_fns[nm][0], sel_fns[nm][1], (masked64_t_dev, gid64_t_dev),
                        (masked64_t_dev, gid64_t_dev, rt_zero_f), args.iters, args.warm)
        results["sel"][nm] = t
        if sel_base is None:
            sel_base = t["inblk_us"]
        print(f"  R=64  {nm:38s}  inblk={t['inblk_us']:6.2f} us  k1={t['k1_us']:6.2f} us  "
              f"({t['inblk_us'] - sel_base:+.1f} us)")

    print("\n=== Timing 3: Full K_F (`_scores + _select`, FP8 comp) V2.1 vs V4 (C=131072, ok==100%) ===")
    kf64_base = None
    for nm in kf_l4_names:
        t = _time_k1_k4(dev, kf_fns[nm][0], kf_fns[nm][1], kf64_131_t, (*kf64_131_t, rt_zero_i), args.iters, args.warm)
        results["kf_l4_131k"][nm] = t
        if kf64_base is None:
            kf64_base = t["inblk_us"]
        print(f"  L4 R=64  {nm:35s}  inblk={t['inblk_us']:6.2f} us  k1={t['k1_us']:6.2f} us  "
              f"({t['inblk_us'] - kf64_base:+.1f} us)")

    kf16_base = None
    for nm in kf_l1_names:
        t = _time_k1_k4(dev, kf_fns[nm][0], kf_fns[nm][1], kf16_131_t, (*kf16_131_t, rt_zero_i), args.iters, args.warm)
        results["kf_l1_131k"][nm] = t
        if kf16_base is None:
            kf16_base = t["inblk_us"]
        print(f"  L1 R=16  {nm:35s}  inblk={t['inblk_us']:6.2f} us  k1={t['k1_us']:6.2f} us  "
              f"({t['inblk_us'] - kf16_base:+.1f} us)")

    if args.c262:
        print("\n=== Timing 4: Full K_F L=4 R=64 C=262144 FP8 (ok==64/64) ===")
        b262 = None
        c262_names = ("qsa_dec_front_l4", "qsa_dec_front_l4_v4_nosb_640",
                      "qsa_dec_front_l4_v4_sad_640", "qsa_dec_front_l4_v4_nosb_576")
        for nm in c262_names:
            t = _time_k1_k4(dev, kf_fns[nm][0], kf_fns[nm][1], kf64_262_t, (*kf64_262_t, rt_zero_i),
                            args.iters, args.warm)
            results["kf_l4_262k"][nm] = t
            if b262 is None:
                b262 = t["inblk_us"]
            print(f"  L4 R=64 262k  {nm:32s}  inblk={t['inblk_us']:6.2f} us  k1={t['k1_us']:6.2f} us  "
                  f"({t['inblk_us'] - b262:+.1f} us)")

    # ================================================================================= Exact Step Savings Summary
    best_kf64_nm = min(kf_l4_names[1:], key=lambda n: results["kf_l4_131k"][n]["inblk_us"])
    best_kf16_nm = min(kf_l1_names[1:], key=lambda n: results["kf_l1_131k"][n]["inblk_us"])
    kf_base_ms = (12 * results["kf_l4_131k"]["qsa_dec_front_l4"]["inblk_us"]
                  + 3 * results["kf_l1_131k"]["qsa_dec_front_l1"]["inblk_us"]) / 1e3
    kf_best_ms = (12 * results["kf_l4_131k"][best_kf64_nm]["inblk_us"]
                  + 3 * results["kf_l1_131k"][best_kf16_nm]["inblk_us"]) / 1e3
    summary = dict(results=results, kf_base_ms=kf_base_ms, kf_best_ms=kf_best_ms,
                   best=dict(kf64=best_kf64_nm, kf16=best_kf16_nm))

    print("\n=== Decode Step Impact (`12 x R=64 + 3 x R=16`, C=131072 FP8, in-block) ===")
    print(f"  K_F  best ({best_kf64_nm} / {best_kf16_nm}): {kf_base_ms:.3f} -> {kf_best_ms:.3f} ms  "
          f"({kf_best_ms - kf_base_ms:+.3f} ms/step)")
    if results["ks"]:
        ks_cands = ("qsa_dec_count_emit_v4_fori", "qsa_dec_count_emit_v4_flat")
        best_ks64_nm = min(ks_cands, key=lambda n: results["ks"]["R64"][n]["inblk_us"])
        best_ks16_nm = min(ks_cands, key=lambda n: results["ks"]["R16"][n]["inblk_us"])
        ks_base_ms = (12 * results["ks"]["R64"]["qsa_dec_count_emit_compact"]["inblk_us"]
                      + 3 * results["ks"]["R16"]["qsa_dec_count_emit_compact"]["inblk_us"]) / 1e3
        ks_best_ms = (12 * results["ks"]["R64"][best_ks64_nm]["inblk_us"]
                      + 3 * results["ks"]["R16"][best_ks16_nm]["inblk_us"]) / 1e3
        tot_delta_ms = (kf_best_ms - kf_base_ms) + (ks_best_ms - ks_base_ms)
        summary.update(ks_base_ms=ks_base_ms, ks_best_ms=ks_best_ms, total_delta_ms=tot_delta_ms)
        summary["best"].update(ks64=best_ks64_nm, ks16=best_ks16_nm)
        print(f"  K_S' best ({best_ks64_nm} / {best_ks16_nm}): {ks_base_ms:.3f} -> {ks_best_ms:.3f} ms  "
              f"({ks_best_ms - ks_base_ms:+.3f} ms/step)")
        print(f"  TOTAL ORTHOGONAL SAVINGS: {tot_delta_ms:+.3f} ms/step  (elapsed {time.time() - t_start:.1f} s)")
    else:
        print(f"  (K_S' skipped via --skip-ks; elapsed {time.time() - t_start:.1f} s)")

    out_dir = os.environ.get("VIBESYS_ARTIFACTS_DIR")
    if out_dir:
        p = Path(out_dir) / "kf_ks_v4_summary.json"
        p.write_text(json.dumps(summary, indent=2))
        print(f"  Wrote {p}")


if __name__ == "__main__":
    main()
