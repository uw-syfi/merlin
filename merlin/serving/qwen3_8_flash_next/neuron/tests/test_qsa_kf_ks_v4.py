"""Tests for K_F `_select` V4 straight-line ladder (S-A..S-D, K2=768/640) and K_S' V4 (KS-1 + KS-2, fori & flat).

    PYTHONPATH=/home/ec2-user/merlin.worktrees/agy-decode-mtp \
      /home/ec2-user/sim/.venv/bin/pytest \
      merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_kf_ks_v4.py -q
"""

from __future__ import annotations

import ast
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FP  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd_nki as KF  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_qsa_front_pd import (  # noqa: E402
    Sim,
    _assert_compacted,
    _bits_equal,
    _compile,
    _kf_args,
    _pool,
    _today_radix,
)

NEURONX_CC = shutil.which("neuronx-cc") is not None


@pytest.fixture(autouse=True)
def ks2():
    SH.configure(2, sink=True)
    yield
    SH.configure(4)


# ------------------------------------------------------------------------------------------ CPU AST audit
def test_v4_static_sdk233_invariants():
    """Pure-CPU AST audit of K_F V4 + K_S' V4 code for SDK 2.33 safety rules & B03 entry uniqueness."""
    src = Path(KF.__file__).read_text()
    v4_src = "# " + src.split("# ============================================================================================= K_F V4", 1)[1]
    assert "oob_mode.skip" not in v4_src
    tree = ast.parse(v4_src)
    BIT_OPS = {"bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift"}
    ARITH_OPS = {"add", "subtract", "multiply", "maximum", "minimum", "equal", "not_equal", "less", "less_equal",
                 "greater", "greater_equal"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        fn = node.func.attr
        kw = {k.arg: k.value for k in node.keywords}
        if fn in ("tensor_scalar", "scalar_tensor_tensor") and "op0" in kw and "op1" in kw:
            o0 = kw["op0"].attr if isinstance(kw["op0"], ast.Attribute) else ""
            o1 = kw["op1"].attr if isinstance(kw["op1"], ast.Attribute) else ""
            assert not ((o0 in BIT_OPS and o1 in ARITH_OPS) or (o0 in ARITH_OPS and o1 in BIT_OPS)), (
                f"mixed arith+bitwise in {fn} at L{node.lineno}: {o0}, {o1}"
            )
        if "dst" in kw and isinstance(kw["dst"], ast.Call) and isinstance(kw["dst"].func, ast.Attribute):
            assert kw["dst"].func.attr != "view", f".view() on dst= at L{node.lineno}"
    # Every nc_n_gather in K_F V4 + K_S' V4 must use un-sliced dst & data (B02 safety)
    gathers = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr == "nc_n_gather"]
    assert len(gathers) == 4, f"expected 4 nc_n_gather calls in V4 code (3 K_F + 1 K_S), found {len(gathers)}"
    for g in gathers:
        kw = {k.arg: k.value for k in g.keywords}
        assert not isinstance(kw["dst"], ast.Subscript), f"sliced dst in nc_n_gather at L{g.lineno} (B02!)"
        assert not isinstance(kw["data"], ast.Subscript), f"sliced data in nc_n_gather at L{g.lineno} (B02!)"

    # All V4 entries must have distinct top-level qualnames (B03 safety)
    v4_names = [
        "qsa_dec_front_l4_v4_sa", "qsa_dec_front_l4_v4_sab", "qsa_dec_front_l4_v4_sabc",
        "qsa_dec_front_l4_v4_sabcd_768", "qsa_dec_front_l4_v4_sabcd_640",
        "qsa_dec_front_l1_v4_sabcd_768", "qsa_dec_front_l1_v4_sabcd_640",
        "qsa_dec_front_sel_v4_sa", "qsa_dec_front_sel_v4_sab", "qsa_dec_front_sel_v4_sabc",
        "qsa_dec_front_sel_v4_sabcd_768", "qsa_dec_front_sel_v4_sabcd_640",
        "qsa_dec_front_sel_v4_sabcd_768_probe", "qsa_dec_front_sel_v4_sabcd_640_probe",
        "qsa_dec_front_l4_v4_nosb_640", "qsa_dec_front_l4_v4_sad_640", "qsa_dec_front_l4_v4_nosb_576",
        "qsa_dec_front_l4_v4_nosb_640_dbg", "qsa_dec_front_l1_v4_nosb_640", "qsa_dec_front_l1_v4_nosb_640_dbg",
        "qsa_dec_front_sel_v4_nosb_640", "qsa_dec_front_sel_v4_sad_640", "qsa_dec_front_sel_v4_nosb_576",
        "qsa_dec_front_sel_v4_nosb_640_probe", "qsa_dec_front_sel_v4_nosb_576_probe",
        "qsa_dec_count_emit_v4_fori", "qsa_dec_count_emit_v4_flat", "qsa_dec_count_emit_v4_fori_force_gid",
        "qsa_dec_count_emit_v4_uncomp_fori", "qsa_dec_count_emit_v4_uncomp_flat",
    ]
    qnames = [getattr(KF, nm).__qualname__ for nm in v4_names]
    assert len(set(qnames)) == len(v4_names)
    # Every entry registered in qsa_decode_front_pd.ENTRIES must exist on KF
    for nm in FP.ENTRIES:
        assert hasattr(KF, nm), f"FP.ENTRIES member {nm!r} missing on qsa_decode_front_pd_nki"


def test_front_pd_v4_wiring_and_env_toggles(monkeypatch):
    """Verify default K_F V4 (`nosb_576`) + K_S' V4 (`v4_fori` for R <= 64, V3 for R > 64) dispatch & env overrides."""
    monkeypatch.delenv(FP.KF_V4_ENV, raising=False)
    monkeypatch.delenv(FP.KS_V4_ENV, raising=False)
    assert FP.kf_v4_mode() == "nosb_576"
    assert FP.ks_v4_enabled() is True
    for L in (1, 3, 4, 5):
        assert FP.select_kf_kernel_name(L) == f"qsa_dec_front_l{L}_v4_nosb_576"
        assert FP.select_kf_kernel_name(L, dbg=True) == f"qsa_dec_front_l{L}_v4_nosb_576_dbg"
        assert FP.select_kf_kernel_name(L) in FP.ENTRIES
        assert FP.select_kf_kernel_name(L, dbg=True) in FP.ENTRIES
    # K_S' crossover: <= 64 -> V4_fori; > 64 -> V3 compact; uncompacted -> qsa_dec_count_emit
    for rc in (4, 16, 30, 48, 64):
        assert FP.select_ks_kernel_name(rc, compact=True) == "qsa_dec_count_emit_v4_fori"
    for rc in (72, 80, 96, 128):
        assert FP.select_ks_kernel_name(rc, compact=True) == "qsa_dec_count_emit_compact"
    assert FP.select_ks_kernel_name(64, compact=False) == "qsa_dec_count_emit"

    # Env overrides
    monkeypatch.setenv(FP.KS_V4_ENV, "0")
    assert FP.select_ks_kernel_name(64, compact=True) == "qsa_dec_count_emit_compact"
    for env_val, want_mode, want_l4 in (
        ("0", "", "qsa_dec_front_l4"),
        ("off", "", "qsa_dec_front_l4"),
        ("sad_640", "sad_640", "qsa_dec_front_l4_v4_sad_640"),
        ("nosb_640", "nosb_640", "qsa_dec_front_l4_v4_nosb_640"),
        ("1", "nosb_576", "qsa_dec_front_l4_v4_nosb_576"),
    ):
        monkeypatch.setenv(FP.KF_V4_ENV, env_val)
        assert FP.kf_v4_mode() == want_mode
        assert FP.select_kf_kernel_name(4) == want_l4
        assert FP.select_kf_kernel_name(4) in FP.ENTRIES
        assert FP.select_kf_kernel_name(4, dbg=True) in FP.ENTRIES
    monkeypatch.setenv(FP.KF_V4_ENV, "bogus")
    with pytest.raises(ValueError):
        FP.kf_v4_mode()


# ------------------------------------------------------------------------------------------ K_S' V4 simulator
@pytest.mark.parametrize("R", [4, 8, 16, 24, 30, 32, 48, 64, 96, 128])
def test_ks_v4_compact_and_uncomp_all_shapes_sim(R):
    """K_S' V4 (`fori`, `flat`, `uncomp_fori`, `uncomp_flat`) bit-exact vs K_S' V3 across single-chunk (R<=64),
    odd-RP (R=30 -> RP=15 -> M_p=16), and 2-chunk (R=96/128) shapes."""
    C = 16384
    NL = C // 8
    g = torch.Generator().manual_seed(1700 + R)
    cands = []
    for s in (0, 1):
        vals = torch.randn(R, SH.K_SEL, generator=g) * 3.0
        ids = torch.stack([torch.randperm(NL, generator=g)[:SH.K_SEL] for _ in range(R)]).to(torch.int32)
        cands.append(torch.stack([vals, FP.lgid_of(ids, s)], 0))
    allc = torch.cat(cands, 0)
    pos = torch.randint(0, C, (R,), generator=g, dtype=torch.int32)
    pos[0] = 0
    for j in range(min(4, R)):
        pos[j] = 100 + j  # hits all pos % 4 in {0, 1, 2, 3} open-group causal tail lengths

    ks_v3_u = Sim(KF.qsa_dec_count_emit)
    ks_v3_c = Sim(KF.qsa_dec_count_emit_compact)
    ks_v4_f = Sim(KF.qsa_dec_count_emit_v4_fori)
    ks_v4_l = Sim(KF.qsa_dec_count_emit_v4_flat)
    ks_v4_uf = Sim(KF.qsa_dec_count_emit_v4_uncomp_fori)
    ks_v4_ul = Sim(KF.qsa_dec_count_emit_v4_uncomp_flat)

    for s in (0, 1):
        gid = SH.gid_table(NL, s)
        gu3, vu3 = ks_v3_u[2](cands[s], allc, pos, gid)
        gc3, vc3 = ks_v3_c[2](cands[s], allc, pos, gid)

        gf, vf = ks_v4_f[2](cands[s], allc, pos, gid)
        gl, vl = ks_v4_l[2](cands[s], allc, pos, gid)
        guf, vuf = ks_v4_uf[2](cands[s], allc, pos, gid)
        gul, vul = ks_v4_ul[2](cands[s], allc, pos, gid)

        assert torch.equal(gf, gc3) and _bits_equal(vf, vc3), ("fori", R, s)
        assert torch.equal(gl, gc3) and _bits_equal(vl, vc3), ("flat", R, s)
        assert torch.equal(guf, gu3) and _bits_equal(vuf, vu3), ("uncomp_fori", R, s)
        assert torch.equal(gul, gu3) and _bits_equal(vul, vu3), ("uncomp_flat", R, s)


@pytest.mark.parametrize("shard", [0, 1])
def test_ks_v4_edge_counts_sim(shard):
    """K_S' V4 (`fori` + `flat`) across exact valid-count boundaries {0, 1, 127..129, 255..257, 383..385, 511, 512}."""
    nvs = [0, 1, 127, 128, 129, 255, 256, 257, 383, 384, 385, 511, 512, 0, 256, 512]
    R, K = len(nvs), SH.K_SEL
    g = torch.Generator().manual_seed(191 + shard)
    own_v = torch.empty(R, K, dtype=torch.float32)
    oth_v = torch.empty(R, K, dtype=torch.float32)
    own_ids = torch.arange(K, dtype=torch.int32).unsqueeze(0).expand(R, K).contiguous()
    oth_ids = torch.arange(K, dtype=torch.int32).unsqueeze(0).expand(R, K).contiguous()
    for r, nv in enumerate(nvs):
        perm = torch.randperm(K, generator=g)
        v_o = torch.full((K,), -10.0, dtype=torch.float32) - torch.arange(K, dtype=torch.float32) * 1e-3
        if nv > 0:
            v_o[perm[:nv]] = 10.0 - torch.arange(nv, dtype=torch.float32) * 1e-3
        own_v[r] = v_o
        v_x = torch.full((K,), -20.0, dtype=torch.float32) - torch.arange(K, dtype=torch.float32) * 1e-3
        if K - nv > 0:
            v_x[:K - nv] = 5.0 - torch.arange(K - nv, dtype=torch.float32) * 1e-3
        oth_v[r] = v_x
    c_own = torch.stack([own_v, FP.lgid_of(own_ids, shard)], 0)
    c_oth = torch.stack([oth_v, FP.lgid_of(oth_ids, 1 - shard)], 0)
    allc = torch.cat([c_own, c_oth] if shard == 0 else [c_oth, c_own], 0)
    pos = torch.full((R,), 4099, dtype=torch.int32)
    pos[0] = 0
    gid = SH.gid_table(2048, shard)
    gu, vu = Sim(KF.qsa_dec_count_emit)[2](c_own, allc, pos, gid)
    for fn in (KF.qsa_dec_count_emit_v4_fori, KF.qsa_dec_count_emit_v4_flat):
        gc, vc = Sim(fn)[2](c_own, allc, pos, gid)
        _assert_compacted(gc, vc, gu, vu)
        got_nvs = [int((vc[r, :K * Q.RATIO].view(K, Q.RATIO)[:, 0] > 0.5).sum().item()) for r in range(R)]
        assert got_nvs == nvs, (fn.__name__, got_nvs)


@pytest.mark.parametrize("R,C", [(16, 16384), (30, 16384), (64, 262144), (96, 131072)])
def test_ks_v4_ties_edge_keys_and_262k_sim(R, C):
    """K_S' V4 (`fori`, `flat`, `fori_force_gid`) bit-exact vs K_S' V3 on extreme FP32 edge keys, subnormals,
    all-NEG, mixed -0.0/+0.0, 1024-way ties, asymmetric LNC2 tie programs (B08), and 262k max gid (65,535)."""
    NL, K = C // 8, SH.K_SEL
    g = torch.Generator().manual_seed(1900 + R + C)
    vals = [torch.randn(R, K, generator=g) * 5.0 for _ in (0, 1)]
    ids = [torch.stack([torch.randperm(NL, generator=g)[:K] for _ in range(R)]).to(torch.int32) for _ in (0, 1)]
    # Force max local group ID (NL - 1 -> gid up to 65,535 at C=262,144) into row 0
    ids[0][0, 0] = NL - 1
    ids[1][0, 0] = NL - 1
    # Prog 0 rows: tie-free extreme values, all-NEG, subnormals (reg_tie = 0 on prog 0!)
    vals[0][0] = torch.linspace(-1e29, -1e20, K, dtype=torch.float32)
    vals[1][0] = torch.linspace(-5e28, -2e20, K, dtype=torch.float32)
    vals[0][1] = torch.linspace(1e20, 1e35, K, dtype=torch.float32)
    vals[1][1] = torch.linspace(2e20, 5e34, K, dtype=torch.float32)
    vals[0][2] = torch.full((K,), Q._NEG, dtype=torch.float32)
    vals[1][2] = torch.full((K,), Q._NEG, dtype=torch.float32)
    vals[0][3] = torch.linspace(1e-42, 1e-36, K, dtype=torch.float32)
    vals[1][3] = torch.linspace(-1e-36, -1e-42, K, dtype=torch.float32)
    # Prog 1 rows: heavy ties (reg_tie = 1 on prog 1 -> asymmetric LNC2 sync!)
    r_p1 = R // 2
    vals[0][r_p1] = torch.full((K,), 1.25, dtype=torch.float32)
    vals[1][r_p1] = torch.full((K,), 1.25, dtype=torch.float32)
    vals[0][r_p1 + 1] = torch.full((K,), -0.0, dtype=torch.float32)
    vals[1][r_p1 + 1] = torch.full((K,), +0.0, dtype=torch.float32)
    vals[0][r_p1 + 2] = torch.cat([torch.full((200,), 3.0), torch.full((200,), -2.5), torch.full((112,), -9.0)])
    vals[1][r_p1 + 2] = torch.cat([torch.full((100,), 3.0), torch.full((300,), -2.5), torch.full((112,), -9.0)])
    vals[0][r_p1 + 3] = torch.full((K,), 0.0, dtype=torch.float32)
    vals[1][r_p1 + 3] = torch.full((K,), 0.0, dtype=torch.float32)

    cands = [torch.stack([vals[s], FP.lgid_of(ids[s], s)], 0) for s in (0, 1)]
    allc = torch.cat(cands, 0)
    pos = torch.randint(0, C, (R,), generator=g, dtype=torch.int32)
    pos[0], pos[r_p1] = 0, C - 1

    ks_v3 = Sim(KF.qsa_dec_count_emit_compact)
    ks_v4_f = Sim(KF.qsa_dec_count_emit_v4_fori)
    ks_v4_l = Sim(KF.qsa_dec_count_emit_v4_flat)
    ks_v4_fg = Sim(KF.qsa_dec_count_emit_v4_fori_force_gid)

    for s in (0, 1):
        gid = SH.gid_table(NL, s)
        g3, v3 = ks_v3[2](cands[s], allc, pos, gid)
        gf, vf = ks_v4_f[2](cands[s], allc, pos, gid)
        gl, vl = ks_v4_l[2](cands[s], allc, pos, gid)
        gfg, vfg = ks_v4_fg[2](cands[s], allc, pos, gid)
        assert torch.equal(gf, g3) and _bits_equal(vf, v3), ("fori", R, C, s)
        assert torch.equal(gl, g3) and _bits_equal(vl, v3), ("flat", R, C, s)
        assert torch.equal(gfg, g3) and _bits_equal(vfg, v3), ("force_gid", R, C, s)


# ------------------------------------------------------------------------------------------ K_F V4 simulator
@pytest.mark.parametrize("arm", ["sa", "sab", "sabc", "sabcd_768", "sabcd_640"])
def test_kf_l4_v4_ladder_bitwise_sim(arm):
    """Full K_F L=4 V4 ladder arms vs K_F V2.1 (FP8 comp_pool, all seq_inputs edge classes, R=32/64)."""
    R, L, C, nblk, shard = 32, 4, 16384, 300, 1
    comp = _pool(nblk, seed=55, dtype=torch.float8_e4m3fn)
    q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=71,
                                cls=("gauss", "ties", "zero", "few", "pos0", "last", "pad", "gauss"))
    gid = SH.gid_table(lbt.shape[1] * SH.GPB, shard)
    ref = Sim(KF.qsa_dec_front_l4)[2](q, comp, lbt, gid, pos.to(torch.int32))
    got = Sim(getattr(KF, f"qsa_dec_front_l4_v4_{arm}"))[2](q, comp, lbt, gid, pos.to(torch.int32))
    assert FP.cand_set_bad(got, ref[0], ref[1]) == (None, None), arm


@pytest.mark.parametrize("arm", ["sabcd_768", "sabcd_640"])
def test_kf_l1_v4_bitwise_sim(arm):
    """Full K_F L=1 V4 (MTP pass 2..k, R=16, FP8 comp_pool) bit-exact vs K_F V2.1."""
    R, L, C, nblk, shard = 16, 1, 16384, 300, 0
    comp = _pool(nblk, seed=59, dtype=torch.float8_e4m3fn)
    q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=79)
    gid = SH.gid_table(lbt.shape[1] * SH.GPB, shard)
    ref = Sim(KF.qsa_dec_front_l1)[2](q, comp, lbt, gid, pos.to(torch.int32))
    got = Sim(getattr(KF, f"qsa_dec_front_l1_v4_{arm}"))[2](q, comp, lbt, gid, pos.to(torch.int32))
    assert FP.cand_set_bad(got, ref[0], ref[1]) == (None, None), arm


@pytest.mark.parametrize("arm", ["sa", "sab", "sabc", "sabcd_768", "sabcd_640"])
@pytest.mark.parametrize("NL", [2048, 32768])
def test_kf_sel_v4_adversarial_and_262k_sim(arm, NL):
    """Standalone `_select` V4 ladder across normal, pad, short, non-monotone, 900 ties, bf16 ties, and NL=32768 (262k,
    3-digit S-B `idi` broadcast + 8-round Radix-4 `lstar`)."""
    R, shard = 16, 0
    g = torch.Generator().manual_seed(277 + NL)
    x = torch.randn(R, NL, generator=g, dtype=torch.float32)
    x[0, :] = Q._NEG
    x[1, 100:] = Q._NEG
    x[2, 512:] = Q._NEG
    x[3, :] = Q._NEG
    x[3, :100] = 2.0
    x[3, 600:620] = 3.0
    x[4, :900] = 1.5
    x[5, :900] = torch.linspace(1.0, 1.0 + 1e-4, 900)
    gid = SH.gid_table(NL, shard)
    got = Sim(getattr(KF, f"qsa_dec_front_sel_v4_{arm}"))[2](x, gid)
    lv, li = _today_radix(x)
    assert FP.cand_set_bad(got, lv, FP.lgid_of(li, shard)) == (None, None), (arm, NL)


@pytest.mark.parametrize("k2_tag", ["768", "640"])
def test_kf_sel_v4_ties_zero_fallback_and_subnormal_guard_sim(k2_tag):
    """Verify (1) straight-line Radix-4 `lstar` certifies `ok == 1` on `cge <= 600` ties for BOTH K2=768 and K2=640,
    and (2) S-C IEEE-754 guard sets `ok == 0` ONLY on rows with `-0.0` or bf16 subnormal (`0x00010000`) above H < 0,
    while the full entry recovers 100% bit-exact via `_exact_select` fallback."""
    R, NL, shard = 16, 2048, 1
    g = torch.Generator().manual_seed(323)
    x = torch.linspace(-2.0, -1.0, NL, dtype=torch.float32).unsqueeze(0).expand(R, NL).clone()
    tie_specs = [
        (511, 2, 5.0), (510, 5, 5.0), (500, 20, 5.0), (480, 50, 5.0),
        (460, 100, 5.0), (400, 200, 5.0), (511, 50, -0.5), (500, 61, 3.25),
    ]
    for r, (n_above, n_tie, tval) in enumerate(tie_specs):
        perm = torch.randperm(NL, generator=g)
        x[r, perm[:n_above]] = 10.0 + torch.linspace(0.01, 5.0, n_above)
        if r == 0:
            x[r, :] = torch.linspace(-2.0, -1.0, NL, dtype=torch.float32)
            x[r, 1:512] = 10.0 + torch.linspace(0.01, 5.0, 511)
            x[r, 0] = tval
            x[r, NL - 1] = tval
        else:
            x[r, perm[n_above:n_above + n_tie]] = tval
    x[8] = torch.randn(NL, generator=g, dtype=torch.float32) + 2.0
    x[9, :] = Q._NEG
    x[10, 100:] = Q._NEG
    x[11, 512:] = Q._NEG
    x[12] = -SH.gid_table(NL, shard) * Q._TIE_EPS
    for r, (n_above, n_tie, tval) in enumerate(((511, 3, 2.0), (490, 45, 7.5), (450, 120, 4.0)), start=13):
        perm = torch.randperm(NL, generator=g)
        x[r, perm[:n_above]] = 10.0 + torch.linspace(0.01, 5.0, n_above)
        x[r, perm[n_above:n_above + n_tie]] = tval

    gid = SH.gid_table(NL, shard)
    probe_fn = getattr(KF, f"qsa_dec_front_sel_v4_sabcd_{k2_tag}_probe")
    full_fn = getattr(KF, f"qsa_dec_front_sel_v4_sabcd_{k2_tag}")

    cand, ok = Sim(probe_fn)[2](x, gid)
    assert bool((ok == 1.0).all()), (k2_tag, ok.flatten().tolist())
    lv, li = _today_radix(x)
    assert FP.cand_set_bad(cand, lv, FP.lgid_of(li, shard)) == (None, None), k2_tag

    # Inject -0.0 into row 2 and bf16 subnormal (0x00010000) into row 10 (with H < 0 so they enter top-512)
    x_sub = torch.linspace(-2.0, -0.5, NL, dtype=torch.float32).unsqueeze(0).expand(R, NL).clone()
    neg_zero = torch.tensor(-0.0, dtype=torch.float32)
    bf16_sub = torch.tensor(0x00010000, dtype=torch.int32).view(torch.float32)
    x_sub[2, 17] = neg_zero
    x_sub[10, 33] = bf16_sub
    _, ok_sub = Sim(probe_fn)[2](x_sub, gid)
    assert float(ok_sub[2, 0].item()) == 0.0 and float(ok_sub[10, 0].item()) == 0.0
    normal_rows = [r for r in range(R) if r not in (2, 10)]
    assert bool((ok_sub[normal_rows, 0] == 1.0).all()), ok_sub.flatten().tolist()

    cand_sub = Sim(full_fn)[2](x_sub, gid)
    lv_sub, li_sub = _today_radix(x_sub)
    assert FP.cand_set_bad(cand_sub, lv_sub, FP.lgid_of(li_sub, shard)) == (None, None), k2_tag


@pytest.mark.parametrize("arm", ["nosb_640", "sad_640", "nosb_576"])
def test_kf_v4_nosb_ship_candidates_and_dbg_sim(arm):
    """Bit-exact parity of shipped V4 candidates (`nosb_640`, `sad_640`, `nosb_576`) + `_dbg` (cand & masked) vs V2.1."""
    R, L, C, nblk, shard = 32, 4, 16384, 300, 1
    comp = _pool(nblk, seed=65, dtype=torch.float8_e4m3fn)
    q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=81,
                                cls=("gauss", "ties", "zero", "few", "pos0", "last", "pad", "gauss"))
    gid = SH.gid_table(lbt.shape[1] * SH.GPB, shard)
    ref_c, ref_m = Sim(KF.qsa_dec_front_l4_dbg)[2](q, comp, lbt, gid, pos.to(torch.int32))
    got_c, got_m = Sim(getattr(KF, f"qsa_dec_front_l4_v4_{arm}_dbg"))[2](q, comp, lbt, gid, pos.to(torch.int32))
    assert _bits_equal(got_m, ref_m), arm
    assert FP.cand_set_bad(got_c, ref_c[0], ref_c[1]) == (None, None), arm
    got_l4 = Sim(getattr(KF, f"qsa_dec_front_l4_v4_{arm}"))[2](q, comp, lbt, gid, pos.to(torch.int32))
    assert FP.cand_set_bad(got_l4, ref_c[0], ref_c[1]) == (None, None), arm
    q1, lbt1, pos1 = FP.seq_inputs(16, 1, C, nblk, seed=83)
    ref1 = Sim(KF.qsa_dec_front_l1)[2](q1, comp, lbt1, gid, pos1.to(torch.int32))
    got1 = Sim(getattr(KF, f"qsa_dec_front_l1_v4_{arm}"))[2](q1, comp, lbt1, gid, pos1.to(torch.int32))
    assert FP.cand_set_bad(got1, ref1[0], ref1[1]) == (None, None), (arm, "L1")


# ------------------------------------------------------------------------------------------ neuronx-cc compile
@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize("name", [
    "qsa_dec_count_emit_v4_fori",
    "qsa_dec_count_emit_v4_flat",
    "qsa_dec_count_emit_v4_uncomp_fori",
    "qsa_dec_count_emit_v4_uncomp_flat",
])
@pytest.mark.parametrize("R", [16, 30, 64, 96])
def test_ks_v4_compiles(name, R, tmp_path, monkeypatch):
    args = [torch.zeros(2, R, 512, dtype=torch.float32),
            torch.zeros(4, R, 512, dtype=torch.float32),
            torch.zeros(R, dtype=torch.int32),
            SH.gid_table(32768, 1)]
    _compile(getattr(KF, name), args, tmp_path, monkeypatch)


@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize("name,R,C", [
    ("qsa_dec_front_l4_v4_sa", 64, 131072),
    ("qsa_dec_front_l4_v4_sab", 64, 131072),
    ("qsa_dec_front_l4_v4_sabc", 64, 131072),
    ("qsa_dec_front_l4_v4_sabcd_768", 64, 131072),
    ("qsa_dec_front_l4_v4_sabcd_640", 64, 131072),
    ("qsa_dec_front_l4_v4_sabcd_768", 64, 262144),
    ("qsa_dec_front_l4_v4_sabcd_640", 64, 262144),
    ("qsa_dec_front_l1_v4_sabcd_768", 16, 131072),
    ("qsa_dec_front_l1_v4_sabcd_640", 16, 131072),
    ("qsa_dec_front_l4_v4_nosb_640", 64, 131072),
    ("qsa_dec_front_l4_v4_sad_640", 64, 131072),
    ("qsa_dec_front_l4_v4_nosb_576", 64, 131072),
    ("qsa_dec_front_l4_v4_nosb_640", 64, 262144),
    ("qsa_dec_front_l4_v4_sad_640", 64, 262144),
    ("qsa_dec_front_l4_v4_nosb_576", 64, 262144),
    ("qsa_dec_front_l1_v4_nosb_640", 16, 131072),
    ("qsa_dec_front_l1_v4_sad_640", 16, 131072),
    ("qsa_dec_front_l1_v4_nosb_576", 16, 131072),
])
def test_kf_v4_compiles_fp8(name, R, C, tmp_path, monkeypatch):
    _compile(getattr(KF, name), _kf_args(R, C, comp_dtype=torch.float8_e4m3fn), tmp_path, monkeypatch)
