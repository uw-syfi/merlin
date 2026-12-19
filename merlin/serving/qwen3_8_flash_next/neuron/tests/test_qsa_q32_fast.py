"""CPU unit, wiring, and NKI-ISA verification tests for served `Q3.2_fast_setup` (`qsa_decode_attn_q32_fast_nki`).

100% self-contained (zero dependency on exploratory probe modules). Runs on any CPU host without `nki` installed via
strict `_nki_cpu_verifier.py` (enforcing SDK 2.33 B01/B02/B07/B08/B14 invariants across LNC2 threads), and verifies:
  1. Static AST, SDK 2.33 safety, `NCC_ISQI001` loop-body DGE safety, and self-contained cherry-pick hygiene across
     `qsa_decode_attn_q32_fast_nki.py`, `qsa_sharded.py`, `bench_q32_fast.py`, and this test file.
  2. Accuracy vs CPU `torch_partial_ref`, exact `fori_trips`, B08 LNC2 `sendrecv` sync, zero `scalar_offset` HWDGE
     reads, exact SWDGE gather count, and bit-exact parity `qsa_decode_attn_q32_fast_320 == qsa_decode_attn_q32_fast_320_nogc`
     across `R in {2, 6, 16, 32, 48, 64, 96}` (covering `decode_self_test`'s odd `Bp=1, 3`), `g_cap in {280, 350, 420,
     450 asym, 512}`, FP8 & BF16 (Phase 1 + Phase 2 `body_ovf`), multi-chunk `lbt`, and resident `tlv` at `R=96`.
  3. B03 `fast_variant` `__qualname__` salting & bit-exact parity.
  4. D1 (zero) vs D2 (dirty finite garbage) bitwise isolation + B07 OOB clamping on both 7-arg & 6-arg entries.
  5. `qsa_sharded` wiring: CPU-import safety, `_decode_attn_fast_source_hash()`, the qsa_decode_attn kernel sets
     ("nki" origin/main's, "nki_fast" this kernel), `_select_decode_attn_kernel()` routing, and end-to-end
     `decode_partials_nki` dispatch (including odd-row padding, `st_raw` contract, `g_count=None` vs `g_count`
     bit-exactness, and "nki" routing to origin/main's kernel).
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import sys
import threading
import types
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_q32_fast as BF
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
from merlin.serving.qwen3_8_flash_next.neuron.tests import _nki_cpu_verifier as ver

F8 = torch.float8_e4m3fn
BF16 = torch.bfloat16

_FORBIDDEN_IMPORTS = (
    "bench_q33",
    "bench_kv_interleaved",
    "qsa_decode_attn_q33_nki",
    "qsa_decode_attn_kv_interleaved_nki",
    "qsa_q32_xray_nki",
    "qsa_q32_x0_xray_nki",
)


@pytest.fixture(autouse=True)
def _ks2_fixture():
    SH.configure(2, sink=True)
    yield
    SH.configure(4)


@pytest.fixture(scope="module")
def cpu_nki_q32_fast():
    """Load `qsa_decode_attn_q32_fast_nki` against strict `_nki_cpu_verifier` in isolation."""
    nki_pkg, nisa_m, nl_m = ver._build_mock_nki_modules()
    counts = {"swdge": 0, "hwdge_scalar": 0, "fori_trips": []}
    lock = threading.Lock()
    orig_dma = nisa_m.dma_copy
    orig_fori = nl_m.fori_loop

    def _counting_dma(dst, src, dge_mode=None, engine=None, oob_mode=None):
        if isinstance(src, ver.AccessPattern):
            if src.vector_offset is not None:
                with lock:
                    counts["swdge"] += 1
            elif src.scalar_offset is not None:
                with lock:
                    counts["hwdge_scalar"] += 1
        return orig_dma(dst, src, dge_mode=dge_mode, engine=engine, oob_mode=oob_mode)

    def _counting_fori(start, stop, body_fn):
        n_start = start.val if hasattr(start, "val") else int(start)
        n_stop = stop.val if hasattr(stop, "val") else int(stop)
        with lock:
            counts["fori_trips"].append(max(0, n_stop - n_start))
        return orig_fori(start, stop, body_fn)

    nisa_m.dma_copy = _counting_dma
    nl_m.fori_loop = _counting_fori

    m_qf = "merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_decode_attn_q32_fast_nki"
    sys_keys = (
        "nki", "nki.isa", "nki.language", "nkilib", "nkilib.core", "nkilib.core.utils",
        "nkilib.core.utils.kernel_assert", m_qf,
    )
    saved = {k: sys.modules.get(k) for k in sys_keys}
    snap = ver.ops_import_snapshot()
    try:
        sys.modules.pop(m_qf, None)
        sys.modules["nki"] = nki_pkg
        sys.modules["nki.isa"] = nisa_m
        sys.modules["nki.language"] = nl_m
        ka = types.ModuleType("nkilib.core.utils.kernel_assert")
        ka.kernel_assert = lambda c, m="": (_ for _ in ()).throw(AssertionError(m)) if not c else None
        for mod_n in ("nkilib", "nkilib.core", "nkilib.core.utils"):
            sys.modules[mod_n] = types.ModuleType(mod_n)
        sys.modules["nkilib.core.utils.kernel_assert"] = ka

        qf_mod = importlib.import_module(m_qf)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        ver.ops_import_restore(snap)  # nor the ops package's attributes (later tests' `from ...ops import`)

    def reset_counts():
        counts["swdge"] = 0
        counts["hwdge_scalar"] = 0
        counts["fori_trips"] = []

    yield types.SimpleNamespace(QF=qf_mod, counts=counts, reset=reset_counts)


# --------------------------------------------------------------------------- 1. Static AST, SDK 2.33 & self-contained
def test_static_ast_sdk233_ncc_isqi001_and_self_contained():
    root = Path(__file__).resolve().parents[1]
    qf_path = root / "ops" / "qsa_decode_attn_q32_fast_nki.py"
    sh_path = root / "ops" / "qsa_sharded.py"
    b_path = root / "bench" / "bench_q32_fast.py"
    t_path = Path(__file__).resolve()

    trees = {p: ast.parse(p.read_text(), filename=str(p)) for p in (qf_path, sh_path, b_path, t_path)}
    qf_tree = trees[qf_path]

    # SDK 2.33 NKI invariants on the kernel file
    e4m3fn = [n.lineno for n in ast.walk(qf_tree) if isinstance(n, ast.Attribute) and n.attr == "float8_e4m3fn"]
    oob_skip = [
        n.lineno for n in ast.walk(qf_tree)
        if isinstance(n, ast.Attribute) and n.attr == "skip"
        and isinstance(n.value, ast.Attribute) and n.value.attr == "oob_mode"
    ]
    missing_oob = [
        n.lineno for n in ast.walk(qf_tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "dma_copy"
        and not any(kw.arg == "oob_mode" for kw in n.keywords)
    ]
    assert not e4m3fn, f"float8_e4m3fn in {qf_path}: {e4m3fn}"
    assert not oob_skip, f"oob_mode.skip in {qf_path}: {oob_skip}"
    assert not missing_oob, f"dma_copy missing explicit oob_mode in {qf_path}: {missing_oob}"

    sendrecv = [n for n in ast.walk(qf_tree) if isinstance(n, ast.Attribute) and n.attr == "sendrecv"]
    assert sendrecv, "B08 LNC2 sendrecv synchronization missing"

    # NCC_ISQI001 guard: zero static DGE (`st_dge` / `dge_mode.none`) inside dynamic `nl.fori_loop` body `body_ovf`
    body_ovfs = [n for n in ast.walk(qf_tree) if isinstance(n, ast.FunctionDef) and n.name == "body_ovf"]
    assert body_ovfs, "body_ovf missing"
    for fn_node in body_ovfs:
        bad_dge = [
            n.lineno for n in ast.walk(fn_node)
            if (isinstance(n, ast.Name) and n.id == "st_dge")
            or (isinstance(n, ast.Attribute) and n.attr == "none"
                and isinstance(n.value, ast.Attribute) and n.value.attr == "dge_mode")
        ]
        assert not bad_dge, f"NCC_ISQI001: static DGE inside body_ovf at lines {bad_dge}"

    qf_defs = {n.name for n in qf_tree.body if isinstance(n, ast.FunctionDef)}
    expected_qf = {"qsa_decode_attn_q32_fast_320", "qsa_decode_attn_q32_fast_320_nogc", "fast_variant"}
    assert expected_qf.issubset(qf_defs), expected_qf - qf_defs

    # Cherry-pick hygiene: none of the 4 shippable files may import exploratory probe modules
    for path, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
            else:
                continue
            for nm in names:
                for bad in _FORBIDDEN_IMPORTS:
                    assert bad not in nm, f"Exploratory import {bad!r} found in {path}:{node.lineno} ({nm!r})"


# --------------------------------------------------------------------------- 2. Accuracy, B08 sync & bit-exact parity
@pytest.mark.parametrize(
    "R,C,g_cap,dtype,asym",
    [
        (2, 16384, 280, F8, False),     # decode_self_test R=2 (Bp=1, <=320)
        (2, 16384, 420, F8, False),     # decode_self_test R=2 (Bp=1, body_ovf)
        (6, 16384, 280, F8, False),     # decode_self_test R=6 (Bp=3 odd, <=320)
        (6, 16384, 420, F8, False),     # decode_self_test R=6 (Bp=3 odd, body_ovf)
        (16, 16384, 280, F8, False),    # MTP p2/p3 <=320 FP8
        (16, 16384, 350, F8, False),    # 321..384 FP8
        (16, 16384, 512, F8, False),    # full_512 FP8
        (16, 16384, 450, F8, True),     # B08 asymmetric LNC2 sync
        (16, 16384, 280, BF16, False),  # BF16 Phase 1
        (16, 16384, 420, BF16, False),  # BF16 Phase 2 body_ovf
        (32, 65536, 280, F8, False),    # multi-chunk lbt (NLB=1024 -> 2 chunks)
        (48, 16384, 280, F8, False),    # B12 K=3
        (64, 16384, 280, F8, False),    # B16 K=3
        (96, 16384, 280, F8, False),    # B24 K=3 (Bp=48 > 32 resident tlv)
    ],
)
def test_q32_fast_accuracy_b08_and_zero_scalar_hwdge(cpu_nki_q32_fast, R, C, g_cap, dtype, asym):
    QF = cpu_nki_q32_fast.QF
    nblk = 256
    special = R >= 16 and not asym
    k_pool, v_pool = BF.make_kv_pools(nblk, dtype=dtype, seed=200 + R + g_cap)
    d = BF.make_attn_inputs(R, C, nblk=nblk, g_cap=g_cap, seed=300 + R + C + g_cap + int(asym),
                            special_rows=special, asym_lnc2=asym)

    want_trip = 1 if (g_cap > 320 or asym) else 0
    Bp = R // 2
    NR2 = (Bp + 1) // 2
    want_swdge = 2 * (2 + Bp * 4 + NR2 * 2 + ((Bp * 2 + NR2 * 2) if want_trip else 0))

    cpu_nki_q32_fast.reset()
    o_gc, st_gc = ver.run_nki_lnc2(
        QF.qsa_decode_attn_q32_fast_320, d["q12"], k_pool, v_pool, d["lbt"], d["groups"], d["vmask"], d["g_count"],
        nprog=2,
    )
    assert cpu_nki_q32_fast.counts["fori_trips"] == [want_trip, want_trip]
    assert cpu_nki_q32_fast.counts["hwdge_scalar"] == 0, cpu_nki_q32_fast.counts["hwdge_scalar"]
    assert cpu_nki_q32_fast.counts["swdge"] == want_swdge, (cpu_nki_q32_fast.counts["swdge"], want_swdge)

    cpu_nki_q32_fast.reset()
    o_ng, st_ng = ver.run_nki_lnc2(
        QF.qsa_decode_attn_q32_fast_320_nogc, d["q12"], k_pool, v_pool, d["lbt"], d["groups"], d["vmask"], nprog=2,
    )
    assert cpu_nki_q32_fast.counts["fori_trips"] == [want_trip, want_trip]
    assert cpu_nki_q32_fast.counts["hwdge_scalar"] == 0
    assert cpu_nki_q32_fast.counts["swdge"] == want_swdge
    assert torch.equal(o_gc.view(torch.int32), o_ng.view(torch.int32))
    assert torch.equal(st_gc.view(torch.int32), st_ng.view(torch.int32))

    o_ref, st_ref = BF.torch_partial_ref(d["q12"], k_pool, v_pool, d["lbt"], d["groups"], d["vmask"])
    rel_o = BF._rel_l2(o_gc, o_ref)
    max_st = float((st_gc - st_ref).abs().max())
    assert rel_o < 2e-3, f"rel_l2(o)={rel_o:.2e} >= 2e-3"
    assert max_st < 5e-3, f"max_abs(stats)={max_st:.2e} >= 5e-3"
    if special:
        assert torch.equal(st_gc[0, :BF.HQ], torch.full((BF.HQ,), -1.0e29, dtype=torch.float32))
        assert torch.equal(st_gc[1, :BF.HQ], torch.zeros((BF.HQ,), dtype=torch.float32))
        assert torch.equal(o_gc[0], torch.zeros((BF.HQ, BF.HD), dtype=torch.float32))


# --------------------------------------------------------------------------- 3. B03 fast_variant qualnames & parity
def test_q32_fast_variant_b03_qualnames(cpu_nki_q32_fast):
    QF = cpu_nki_q32_fast.QF
    v_ng = QF.fast_variant(with_g_count=False, tag="abc1234567")
    v_gc = QF.fast_variant(with_g_count=True, tag="c1_abc1234567")
    assert v_ng.__name__ == v_ng.__qualname__ == "qsa_decode_attn_q32_fast_320_nogc_abc1234567"
    assert v_gc.__name__ == v_gc.__qualname__ == "qsa_decode_attn_q32_fast_320_c1_abc1234567"
    assert v_ng.__qualname__ != v_gc.__qualname__

    k_pool, v_pool = BF.make_kv_pools(256, dtype=F8, seed=601)
    d = BF.make_attn_inputs(16, 16384, nblk=256, g_cap=350, seed=602, special_rows=True)
    o_ref, st_ref = ver.run_nki_lnc2(
        QF.qsa_decode_attn_q32_fast_320, d["q12"], k_pool, v_pool, d["lbt"], d["groups"], d["vmask"], d["g_count"],
        nprog=2,
    )
    o_v1, st_v1 = ver.run_nki_lnc2(v_ng, d["q12"], k_pool, v_pool, d["lbt"], d["groups"], d["vmask"], nprog=2)
    o_v2, st_v2 = ver.run_nki_lnc2(
        v_gc, d["q12"], k_pool, v_pool, d["lbt"], d["groups"], d["vmask"], d["g_count"], nprog=2,
    )
    for o_got, st_got in ((o_v1, st_v1), (o_v2, st_v2)):
        assert torch.equal(o_ref.view(torch.int32), o_got.view(torch.int32))
        assert torch.equal(st_ref.view(torch.int32), st_got.view(torch.int32))


# --------------------------------------------------------------------------- 4. D1/D2 isolation & B07 clamping
@pytest.mark.parametrize("with_gc", [True, False])
def test_q32_fast_dd_zero_vs_dirty_and_b07_clamp(cpu_nki_q32_fast, with_gc):
    QF = cpu_nki_q32_fast.QF
    fn = QF.qsa_decode_attn_q32_fast_320 if with_gc else QF.qsa_decode_attn_q32_fast_320_nogc
    R, C, nblk = 16, 16384, 256
    NLB = C // SH.TOK_PER_SB
    NL = NLB * BF.GPB
    k_dirty, v_dirty = BF.make_kv_pools(nblk, dtype=F8, seed=808)
    d = BF.make_attn_inputs(R, C, nblk=nblk, g_cap=450, seed=809, special_rows=True)

    k_zero = torch.zeros_like(k_dirty)
    v_zero = torch.zeros_like(v_dirty)
    kd_rows = k_dirty.reshape(nblk * BF.GPB, BF.KPOOL * BF.HD)
    vd_rows = v_dirty.reshape(nblk * BF.GPB, BF.KPOOL * BF.HD)
    kz_rows = k_zero.reshape(nblk * BF.GPB, BF.KPOOL * BF.HD)
    vz_rows = v_zero.reshape(nblk * BF.GPB, BF.KPOOL * BF.HD)
    for r in range(R):
        for s in range(BF.NS + 1):
            if bool((d["vmask"][r, s * BF.KPOOL:(s + 1) * BF.KPOOL] > 0.5).any()):
                g_id = int(d["groups"][r, s])
                blk = int(d["lbt"][r, g_id >> 3])
                nr = blk * BF.GPB + (g_id & 7)
                kz_rows[nr].view(torch.uint8).copy_(kd_rows[nr].view(torch.uint8))
                vz_rows[nr].view(torch.uint8).copy_(vd_rows[nr].view(torch.uint8))

    k_dirty[0].view(torch.uint8).copy_(
        Q.to_pool_dtype(torch.full_like(k_dirty[0], 128.0, dtype=BF16), F8).view(torch.uint8)
    )
    v_dirty[0].view(torch.uint8).copy_(
        Q.to_pool_dtype(torch.full_like(v_dirty[0], 128.0, dtype=BF16), F8).view(torch.uint8)
    )

    def _call(kp, vp, lbt, grp):
        args = (d["q12"], kp, vp, lbt, grp, d["vmask"]) + ((d["g_count"],) if with_gc else ())
        return ver.run_nki_lnc2(fn, *args, nprog=2)

    o_d1, st_d1 = _call(k_zero, v_zero, d["lbt"], d["groups"])
    o_d2, st_d2 = _call(k_dirty, v_dirty, d["lbt"], d["groups"])
    assert torch.equal(o_d1.view(torch.int32), o_d2.view(torch.int32))
    assert torch.equal(st_d1.view(torch.int32), st_d2.view(torch.int32))

    grp_oob = d["groups"].clone()
    grp_oob[0, 0] = -99
    grp_oob[1, 5] = NL + 777
    grp_oob[2, 350] = NL + 999
    lbt_oob = d["lbt"].clone()
    lbt_oob[0, 0] = -17
    lbt_oob[1, 1] = nblk + 999
    o_oob, st_oob = _call(k_dirty, v_dirty, lbt_oob, grp_oob)
    assert torch.isfinite(o_oob).all() and torch.isfinite(st_oob).all()


# ------------------------------------------------------------------- 5. qsa_sharded wiring, kernel sets & CPU safety
def test_qsa_sharded_fast_wiring_kernel_sets_and_cpu_safety(cpu_nki_q32_fast, monkeypatch):
    # 5a. CPU import safety (no nki installed -> _DECODE_ATTN_FAST is empty dict)
    assert isinstance(SH._DECODE_ATTN_FAST, dict)
    if "nki" not in sys.modules:
        assert SH._DECODE_ATTN_FAST == {}

    # 5b. source_hash matches qsa_decode_attn_q32_fast_nki.py
    qf_path = Path(__file__).resolve().parents[1] / "ops" / "qsa_decode_attn_q32_fast_nki.py"
    want_hash = hashlib.sha256(qf_path.read_bytes()).hexdigest()[:10]
    got_hash = SH._decode_attn_fast_source_hash()
    assert got_hash == want_hash and len(got_hash) == 10

    # 5c. the qsa_decode_attn kernel sets: "nki" takes origin/main's scores / attention (`_DECODE_NKI_MAIN`), the
    # radix select entries from `_DECODE_NKI`; "nki_fast" takes `_DECODE_NKI` (this kernel via `_DECODE_ATTN_FAST`)
    assert SH.DECODE_ATTN_IMPLS == ("nki", "nki_fast")
    main_k = {k: object() for k in ("scores", "attn")}
    camp_k = {k: object() for k in ("scores", "attn", "topkv")}
    monkeypatch.setattr(SH, "_DECODE_NKI_MAIN", main_k)
    monkeypatch.setattr(SH, "_DECODE_NKI", camp_k)
    for name in ("scores", "attn"):
        assert SH._decode_kernel(name) is main_k[name] and SH._decode_kernel(name, "nki") is main_k[name]
        assert SH._decode_kernel(name, "nki_fast") is camp_k[name]
    assert SH._decode_kernel("topkv", "nki") is camp_k["topkv"] is SH._decode_kernel("topkv", "nki_fast")
    with pytest.raises(ValueError, match="decode kernel set"):
        SH._decode_kernel("attn", "torch_sparse")

    # 5d. _select_decode_attn_kernel routing for ci=0/1, with/without g_count, fast vs legacy
    fake_fast = {k: object() for k in ("attn_fast", "attn_fast_gc", "attn_fast_c1", "attn_fast_gc_c1")}
    fake_leg = {k: object() for k in ("attn", "attn_gc", "attn_c1", "attn_gc_c1")}
    monkeypatch.setattr(SH, "_DECODE_ATTN_FAST", fake_fast)
    monkeypatch.setattr(SH, "_DECODE_NKI", fake_leg)
    assert SH._select_decode_attn_kernel(0, use_fast=True, has_g_count=False) == (fake_fast, "attn_fast")
    assert SH._select_decode_attn_kernel(0, use_fast=True, has_g_count=True) == (fake_fast, "attn_fast_gc")
    assert SH._select_decode_attn_kernel(1, use_fast=True, has_g_count=False) == (fake_fast, "attn_fast_c1")
    assert SH._select_decode_attn_kernel(1, use_fast=True, has_g_count=True) == (fake_fast, "attn_fast_gc_c1")
    assert SH._select_decode_attn_kernel(0, use_fast=False, has_g_count=False) == (fake_leg, "attn")
    assert SH._select_decode_attn_kernel(0, use_fast=False, has_g_count=True) == (fake_leg, "attn_gc")
    assert SH._select_decode_attn_kernel(1, use_fast=False, has_g_count=True) == (fake_leg, "attn_gc_c1")

    monkeypatch.setattr(SH, "_DECODE_ATTN_FAST", {})
    assert SH._select_decode_attn_kernel(0, use_fast=True, has_g_count=False) == (fake_leg, "attn")
    assert SH._select_decode_attn_kernel(0, use_fast=True, has_g_count=True) == (fake_leg, "attn_gc")

    # 5e. End-to-end decode_partials_nki dispatch on CPU (verifier-backed fast_320[_nogc] + =0 fallback check)
    QF = cpu_nki_q32_fast.QF
    calls = []

    def _wrap(tag, fn):
        def _run(*args):
            calls.append(tag)
            return ver.run_nki_lnc2(fn, *args, nprog=2)
        return {SH.DECODE_PROGRAMS: _run}

    def _stub_legacy(tag):
        def _run(q12, *_rest):
            calls.append(tag)
            B, H, D = q12.shape
            return torch.zeros(B, H, D, dtype=torch.float32), torch.zeros(2, B * H, dtype=torch.float32)
        return {SH.DECODE_PROGRAMS: _run}

    monkeypatch.setattr(SH, "_DECODE_ATTN_FAST", {
        "attn_fast": _wrap("fast_nogc", QF.qsa_decode_attn_q32_fast_320_nogc),
        "attn_fast_gc": _wrap("fast_gc", QF.qsa_decode_attn_q32_fast_320),
    })
    monkeypatch.setattr(SH, "_DECODE_NKI", {
        "attn": _stub_legacy("legacy_nogc"),
        "attn_gc": _stub_legacy("legacy_gc"),
    })

    k_pool, v_pool = BF.make_kv_pools(256, dtype=F8, seed=901)
    cache = {"k": k_pool, "v": v_pool}
    for R, want_st_raw in ((16, True), (5, False)):  # R=16 unpadded -> st_raw Tensor; R=5 padded->6 -> st_raw None
        d = BF.make_attn_inputs(R, 16384, nblk=256, g_cap=350, seed=910 + R, special_rows=(R >= 16))
        gr3 = d["groups"][:, None, :]
        va3 = (d["vmask"] > 0.5)[:, None, :]
        o_ref, st_ref = BF.torch_partial_ref(d["q12"], k_pool, v_pool, d["lbt"], d["groups"], d["vmask"])

        calls.clear()
        m1, l1, o1, st1 = SH.decode_partials_nki(d["q12"], cache, d["lbt"], gr3, va3, attn_impl="nki_fast",
                                                 return_stats=True)
        m2, l2, o2, st2 = SH.decode_partials_nki(
            d["q12"], cache, d["lbt"], gr3, va3, attn_impl="nki_fast", return_stats=True, g_count=d["g_count"],
        )
        assert calls == ["fast_nogc", "fast_gc"], calls
        assert (st1 is not None) == want_st_raw and (st2 is not None) == want_st_raw
        if want_st_raw:
            assert tuple(st1.shape) == (2, R * BF.HQ) and torch.equal(st1.view(torch.int32), st2.view(torch.int32))
        assert torch.equal(m1.view(torch.int32), m2.view(torch.int32))
        assert torch.equal(l1.view(torch.int32), l2.view(torch.int32))
        assert torch.equal(o1.view(torch.int32), o2.view(torch.int32))
        assert BF._rel_l2(o1, o_ref) < 2e-3
        assert float((m1.reshape(-1) - st_ref[0]).abs().max()) < 5e-3
        assert float((l1.reshape(-1) - st_ref[1]).abs().max()) < 5e-3

    # without the fast kernels (a CPU-only host) "nki_fast" runs `_DECODE_NKI`'s qsa_decode_attn
    monkeypatch.setattr(SH, "_DECODE_ATTN_FAST", {})
    d16 = BF.make_attn_inputs(16, 16384, nblk=256, g_cap=280, seed=950)
    calls.clear()
    SH.decode_partials_nki(d16["q12"], cache, d16["lbt"], d16["groups"][:, None, :], (d16["vmask"] > 0.5)[:, None, :],
                           attn_impl="nki_fast")
    SH.decode_partials_nki(d16["q12"], cache, d16["lbt"], d16["groups"][:, None, :], (d16["vmask"] > 0.5)[:, None, :],
                           attn_impl="nki_fast", g_count=d16["g_count"])
    assert calls == ["legacy_nogc", "legacy_gc"], calls

    # attn_impl "nki" (the default): origin/main's kernel (`_DECODE_NKI_MAIN["attn"]`), one launch per 64 rows; no
    # stats / g_count
    monkeypatch.setattr(SH, "_DECODE_NKI_MAIN", {"attn": _stub_legacy("main")})
    calls.clear()
    SH.decode_partials_nki(d16["q12"], cache, d16["lbt"], d16["groups"][:, None, :], (d16["vmask"] > 0.5)[:, None, :])
    assert calls == ["main"], calls
    with pytest.raises(ValueError, match="nki_fast"):
        SH.decode_partials_nki(d16["q12"], cache, d16["lbt"], d16["groups"][:, None, :],
                               (d16["vmask"] > 0.5)[:, None, :], g_count=d16["g_count"])
