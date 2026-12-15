"""Unit, static SDK 2.33 AST, `nki.simulate`, and optional `neuronx-cc` compile tests for the fused QSA decode
post-GEMM kernel (`qsa_dec_post_proj_write_*`) and optional LNC2 QKV GEMM (`qsa_dec_qkv_gemm`).

Run on CPU / Neuron image:
    PYTHONPATH=/home/ec2-user/merlin.worktrees/agy-dec-proj /home/ec2-user/sim/.venv/bin/pytest \
      /home/ec2-user/merlin.worktrees/agy-dec-proj/merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_decode_post_proj.py -q
"""

from __future__ import annotations

import ast
import shutil
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_write as DW
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_write_nki as DWK
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

NEURONX_CC = shutil.which("neuronx-cc") is not None


# --------------------------------------------------------------------------------------------- pure-CPU AST & wrapper
def test_decode_write_static_sdk233_invariants():
    """Strict AST audit of `qsa_decode_write_nki.py` for Neuron SDK 2.33 safety rules (B01/B02/B03/B07/B08/B14)."""
    src = Path(DWK.__file__).read_text()
    tree = ast.parse(src)
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "oob_mode.skip" not in src
    assert "nc_n_gather" not in attrs
    assert "fori_loop" not in attrs
    assert "power" not in attrs
    bit_ops = {"bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift"}
    arith_ops = {"add", "subtract", "multiply", "maximum", "minimum", "equal", "not_equal", "less", "less_equal",
                 "greater", "greater_equal"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        fn = node.func.attr
        kw = {k.arg: k.value for k in node.keywords}
        if fn in ("tensor_scalar", "scalar_tensor_tensor") and "op0" in kw and "op1" in kw:
            o0 = kw["op0"].attr if isinstance(kw["op0"], ast.Attribute) else ""
            o1 = kw["op1"].attr if isinstance(kw["op1"], ast.Attribute) else ""
            assert not ((o0 in bit_ops and o1 in arith_ops) or (o0 in arith_ops and o1 in bit_ops)), (
                f"mixed arith+bitwise in {fn} at L{node.lineno}: {o0}, {o1}"
            )
        if "dst" in kw and isinstance(kw["dst"], ast.Call) and isinstance(kw["dst"].func, ast.Attribute):
            assert kw["dst"].func.attr != "view", f".view() on dst= at L{node.lineno}"
        # B14: never combine vector_offset with dge_mode=hwdge
        if fn == "dma_copy" and "dge_mode" in kw:
            src_or_dst = [kw[k] for k in ("src", "dst") if k in kw]
            has_vec_off = any(
                isinstance(n, ast.keyword) and n.arg == "vector_offset"
                for expr in src_or_dst for n in ast.walk(expr)
            )
            if has_vec_off:
                dm = kw["dge_mode"]
                name = dm.id if isinstance(dm, ast.Name) else (dm.attr if isinstance(dm, ast.Attribute) else "")
                assert name not in ("hw", "hwdge"), f"vector_offset with hwdge at L{node.lineno}"

    # B03: every specialized entry point must be a distinct top-level function with unique __qualname__
    entry_names = [
        "qsa_dec_raw_gather",
        "qsa_dec_cache_write_kvrc", "qsa_dec_cache_write_kvrc_scaled",
        "qsa_dec_cache_write_kvr", "qsa_dec_cache_write_kvr_scaled",
        "qsa_dec_post_proj_write_kvrc_s2", "qsa_dec_post_proj_write_kvrc_scaled_s2",
        "qsa_dec_post_proj_write_kvr_s2", "qsa_dec_post_proj_write_kvr_scaled_s2",
        "qsa_dec_post_proj_write_kvrc_hwdge_s2", "qsa_dec_post_proj_write_kvrc_scaled_hwdge_s2",
        "qsa_dec_post_proj_write_kvrc_s4", "qsa_dec_post_proj_write_kvrc_scaled_s4",
        "qsa_dec_post_proj_write_kvr_s4", "qsa_dec_post_proj_write_kvr_scaled_s4",
        "qsa_dec_qkv_gemm",
    ]
    fns = [getattr(DWK, name) for name in entry_names]
    assert len({id(f) for f in fns}) == len(entry_names)
    assert len({f.__qualname__ for f in fns}) == len(entry_names)


def test_decode_write_mode_resolution(monkeypatch):
    monkeypatch.setattr(DW, "_KERNELS", {"dummy": object()})
    for raw, want in (("1", "kvrc"), ("kvrc", "kvrc"), ("kvr", "kvr"), ("0", "off"), ("off", "off"),
                      ("fused", "fused"), ("fused_kvrc", "fused"), ("fused_swdge", "fused"),
                      ("fused_hwdge", "fused_hwdge"), ("fused_kvr", "fused_kvr")):
        monkeypatch.setenv(DW.DEC_WRITE_ENV, raw)
        assert DW.mode("auto") == want
    # `requested="kvr"` (scores_impl="torch") cleanly downgrades fused -> fused_kvr
    monkeypatch.setenv(DW.DEC_WRITE_ENV, "fused")
    assert DW.mode("kvr") == "fused_kvr"
    assert DW.mode("1") == "kvrc"
    monkeypatch.setenv(DW.DEC_WRITE_ENV, "fused_hwdge")
    assert DW.mode("kvr") == "fused_kvr"
    assert DW.mode("off") == "off"
    assert DW.mode("fused") == "fused"


# --------------------------------------------------------------------------------------------- nki.simulate helpers
def _make_sim_helpers():
    nki = pytest.importorskip("nki")
    import ml_dtypes
    import numpy as np

    fp8_np = getattr(ml_dtypes, "float8_e4m3", ml_dtypes.float8_e4m3fn)

    def to_np(t: torch.Tensor):
        t = t.contiguous()
        if t.dtype == torch.bfloat16:
            return t.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        if t.dtype == torch.float8_e4m3fn:
            return t.view(torch.uint8).numpy().view(fp8_np)
        return t.numpy()

    def from_np(a):
        a = np.asarray(a)
        if a.dtype == ml_dtypes.bfloat16:
            return torch.from_numpy(a.view(np.uint16).copy()).view(torch.bfloat16)
        if a.dtype == fp8_np:
            return torch.from_numpy(a.view(np.uint8).copy()).view(torch.float8_e4m3fn)
        return torch.from_numpy(np.ascontiguousarray(a))

    class SimKernel:
        def __init__(self, fn):
            self.sim = nki.simulate(nki.jit(fn))

        def __getitem__(self, grid):
            def call(*args):
                np_args = [to_np(a) for a in args]
                out = self.sim[grid](*np_args)
                return tuple(from_np(o) for o in out) if isinstance(out, (tuple, list)) else from_np(out)
            return call

    return nki, to_np, from_np, SimKernel


def _build_sim_kernels(SimKernel):
    return {
        "raw_gather": SimKernel(DWK.qsa_dec_raw_gather),
        "write_kvrc": SimKernel(DWK.qsa_dec_cache_write_kvrc),
        "write_kvrc_scaled": SimKernel(DWK.qsa_dec_cache_write_kvrc_scaled),
        "write_kvr": SimKernel(DWK.qsa_dec_cache_write_kvr),
        "write_kvr_scaled": SimKernel(DWK.qsa_dec_cache_write_kvr_scaled),
        "post_kvrc_s2": SimKernel(DWK.qsa_dec_post_proj_write_kvrc_s2),
        "post_kvrc_scaled_s2": SimKernel(DWK.qsa_dec_post_proj_write_kvrc_scaled_s2),
        "post_kvr_s2": SimKernel(DWK.qsa_dec_post_proj_write_kvr_s2),
        "post_kvr_scaled_s2": SimKernel(DWK.qsa_dec_post_proj_write_kvr_scaled_s2),
        "post_kvrc_hwdge_s2": SimKernel(DWK.qsa_dec_post_proj_write_kvrc_hwdge_s2),
        "post_kvrc_scaled_hwdge_s2": SimKernel(DWK.qsa_dec_post_proj_write_kvrc_scaled_hwdge_s2),
        "post_kvrc_s4": SimKernel(DWK.qsa_dec_post_proj_write_kvrc_s4),
        "post_kvrc_scaled_s4": SimKernel(DWK.qsa_dec_post_proj_write_kvrc_scaled_s4),
        "post_kvr_s4": SimKernel(DWK.qsa_dec_post_proj_write_kvr_s4),
        "post_kvr_scaled_s4": SimKernel(DWK.qsa_dec_post_proj_write_kvr_scaled_s4),
        "qkv_gemm": SimKernel(DWK.qsa_dec_qkv_gemm),
    }


@pytest.mark.parametrize(
    "rows,tp,kv_shards,ring,kv_dtype,comp_dtype,k_scale,v_scale,write_comp,hwdge,shard",
    [
        # Primary TP4 (Hq=6, kv_shards=2) FP8 decode shapes (R=16, 48, 64, 96; odd Rp=15 -> R=30)
        (16, 4, 2, 8, torch.float8_e4m3fn, torch.float8_e4m3fn, 1.0, 1.0, True, False, 0),
        (30, 4, 2, 8, torch.float8_e4m3fn, torch.float8_e4m3fn, 1.0, 1.0, True, False, 1),
        (48, 4, 2, 8, torch.float8_e4m3fn, torch.float8_e4m3fn, 1.0, 1.0, True, False, 1),
        (64, 4, 2, 8, torch.float8_e4m3fn, torch.float8_e4m3fn, 1.0, 1.0, True, False, 1),
        (96, 4, 2, 16, torch.float8_e4m3fn, torch.float8_e4m3fn, 1.0, 1.0, True, False, 0),
        # HWDGE A/B variant (R=16, 64)
        (16, 4, 2, 8, torch.float8_e4m3fn, torch.float8_e4m3fn, 1.0, 1.0, True, True, 1),
        (64, 4, 2, 8, torch.float8_e4m3fn, torch.float8_e4m3fn, 1.0, 1.0, True, True, 0),
        # BF16 pools, scaled FP8 pools, and kvr (XLA comp write) mode
        (16, 4, 2, 8, torch.bfloat16, torch.bfloat16, 1.0, 1.0, True, False, 1),
        (16, 4, 2, 8, torch.float8_e4m3fn, torch.float8_e4m3fn, 1.5, 2.0, True, False, 0),
        (16, 4, 2, 8, torch.float8_e4m3fn, torch.float8_e4m3fn, 1.0, 1.0, False, False, 1),
        # TP2 (Hq=12, kv_shards=2) and TP8 (Hq=3, kv_shards=4, sink=0)
        (16, 2, 2, 8, torch.float8_e4m3fn, torch.float8_e4m3fn, 1.0, 1.0, True, False, 0),
        (16, 8, 4, 8, torch.bfloat16, torch.bfloat16, 1.0, 1.0, True, False, 2),
    ],
)
def test_post_proj_write_parity_sim(
    rows, tp, kv_shards, ring, kv_dtype, comp_dtype, k_scale, v_scale, write_comp, hwdge, shard, monkeypatch
):
    _, _, _, SimKernel = _make_sim_helpers()
    monkeypatch.setattr(DW, "_KERNELS", _build_sim_kernels(SimKernel))
    res = DW.post_proj_self_test(
        torch.device("cpu"), num_blocks=256, rows=rows, lb=128, ring=ring, tp=tp, kv_shards=kv_shards,
        sink_block=(1 if kv_shards == 2 else 0), shard=shard, kv_dtype=kv_dtype, comp_dtype=comp_dtype,
        k_scale=k_scale, v_scale=v_scale, write_comp=write_comp, hwdge=hwdge, test_qkv_gemm=False,
        log=lambda *a: None,
    )
    assert res["ok"], res


def test_post_proj_write_cross_program_mtp_hit_and_neg_pos_sim(monkeypatch):
    """Adversarial edge case: an MTP 4-token group straddling LNC2 prog 0 -> prog 1 (rows 3, 4, 5, 6 at R=8),
    plus a negative position clamped to 0 and duplicate padding rows hitting SINK."""
    _, _, _, SimKernel = _make_sim_helpers()
    monkeypatch.setattr(DW, "_KERNELS", _build_sim_kernels(SimKernel))
    R, LB, NBLK, RING, H, tp, shard = 8, 64, 64, 8, 2560, 4, 1
    g = torch.Generator().manual_seed(31415)

    def lin(o, i, sc=1.0):
        return (torch.randn(o, i, generator=g) * (sc / i ** 0.5)).to(torch.bfloat16)

    def ln(n):
        return (torch.randn(n, generator=g) * 0.1).to(torch.bfloat16)

    w_full = {
        "q_proj": lin(Q.NUM_HEADS * 2 * Q.HEAD_DIM, H),
        "k_proj": lin(Q.NUM_KV_HEADS * Q.HEAD_DIM, H),
        "v_proj": lin(Q.NUM_KV_HEADS * Q.HEAD_DIM, H),
        "o_proj": lin(H, Q.NUM_HEADS * Q.HEAD_DIM),
        "q_norm": ln(Q.HEAD_DIM),
        "k_norm": ln(Q.HEAD_DIM),
        "idx_qk": lin(Q.IDX_PROJ_ROWS, H, sc=2.0),
        "idx_q_ln": ln(Q.IDX_DIM),
        "idx_k_ln": ln(Q.IDX_DIM),
    }
    w = Q.prepare_qsa_weights(Q.shard_qsa_weights(w_full, shard, tp))
    rope_tab = Q.make_rope_table(LB * 64 + 64)
    x = (torch.randn(R, H, generator=g) * 1.5).to(torch.bfloat16)
    lbt = torch.full((R, LB), 1, dtype=torch.int32)
    # Rows 2, 3 (prog 0) and 4, 5 (prog 1) form a single 4-token group on shard 1 (logical block 3 -> col 1, phys 10)!
    lbt[2:6, 1] = 10
    pos = torch.tensor([-3, 0, 3 * 32 + 4, 3 * 32 + 5, 3 * 32 + 6, 3 * 32 + 7, 0, 0], dtype=torch.int64)
    c_ref = Q.new_cache(NBLK, 1, device="cpu", dtype=torch.bfloat16, ring=RING, comp_dtype=torch.bfloat16)
    c_ref["raw"].copy_((torch.randn(c_ref["raw"].shape, generator=g) * 1.2).to(torch.bfloat16))
    c_got = {k: v.clone() for k, v in c_ref.items()}

    prev_s, prev_sink = SH.KV_SHARDS, SH.SINK_BLOCK
    SH.configure(2, sink=True)
    try:
        sh = torch.tensor([shard], dtype=torch.int64)
        q_r, g_r, qi_r = SH._decode_project_write(x, w, c_ref, rope_tab, pos, lbt, sh, nki_write="off")
        all_out = F.linear(x, w["qkv_idx_proj"])
        q_g, qi_g, sync = DW.post_proj_write(all_out, w, c_got, rope_tab, pos, lbt, sh, kv_shards=2, sink_block=1)
        rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))
        assert rel(q_g, q_r) <= 2e-3
        assert rel(qi_g, qi_r) <= 2e-3
        assert bool(torch.isfinite(sync).all())
        # Physical block 10 must match on all 4 pools, proving cross-program MTP hit (rows 2,3 -> row 5) works!
        for name in ("k", "v", "raw", "comp"):
            assert rel(c_got[name][10], c_ref[name][10]) <= 2e-3, name
    finally:
        SH.configure(prev_s, sink=(prev_sink == 1))


@pytest.mark.parametrize("rows,w_out", [(16, 4224), (48, 4224), (64, 4224), (96, 4224), (16, 2688), (16, 7296)])
def test_qkv_gemm_parity_sim(rows, w_out, monkeypatch):
    _, _, _, SimKernel = _make_sim_helpers()
    monkeypatch.setattr(DW, "_KERNELS", _build_sim_kernels(SimKernel))
    g = torch.Generator().manual_seed(5511 + rows + w_out)
    K_in = 2560
    x = (torch.randn(rows, K_in, generator=g) * 0.5).to(torch.bfloat16)
    w = (torch.randn(w_out, K_in, generator=g) * (1.0 / K_in ** 0.5)).to(torch.bfloat16)
    w_t = w.t().contiguous()
    ref = F.linear(x, w)
    got = DW.qkv_gemm(x, w_t)
    rel = float((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30))
    assert got.shape == ref.shape and got.dtype == torch.bfloat16 and rel <= 5e-3, rel


# --------------------------------------------------------------------------------------------- neuronx-cc compile
@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize("rows,hq,hwdge", [(16, 6, False), (48, 6, False), (64, 6, False), (64, 6, True),
                                           (96, 6, False), (128, 6, False), (64, 12, False)])
def test_post_proj_write_compiles_fp8(rows, hq, hwdge, tmp_path, monkeypatch):
    nki, to_np, _, _ = _make_sim_helpers()
    from nki.framework.compiled import StandaloneKernel

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.chdir(tmp_path)
    nblk, lb, ring = 52000, 2048, 8
    w_out = 2 * hq * 256 + 1152
    fn = DWK.qsa_dec_post_proj_write_kvrc_hwdge_s2 if hwdge else DWK.qsa_dec_post_proj_write_kvrc_s2
    args = [
        torch.zeros(rows, w_out, dtype=torch.bfloat16),
        torch.zeros(131072 + 64, 64, dtype=torch.float32),
        torch.ones(rows, lb, dtype=torch.int32),
        torch.zeros(rows, 1, dtype=torch.int32),
        torch.tensor([[1, 1]], dtype=torch.int32),
        torch.zeros(1, 256, dtype=torch.bfloat16),
        torch.zeros(1, 256, dtype=torch.bfloat16),
        torch.zeros(1, 128, dtype=torch.bfloat16),
        torch.zeros(1, 128, dtype=torch.bfloat16),
        torch.zeros(nblk, 32, 1, 256, dtype=torch.float8_e4m3fn),
        torch.zeros(nblk, 32, 1, 256, dtype=torch.float8_e4m3fn),
        torch.zeros(nblk, ring, 128, dtype=torch.bfloat16),
        torch.zeros(nblk, 8, 128, dtype=torch.float8_e4m3fn),
    ]
    k = nki.jit(fn)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=False,
                                 artifacts_dir=str(tmp_path), _executor=lambda *a, **kw: None)
    k[2](*[to_np(a) for a in args])
    mlir = (tmp_path / "module.mlir").read_text()
    assert mlir.count("oob_is_err=false") == 0, f"found oob_is_err=false in {fn.__name__}"
    assert mlir.count("oob_is_err=true") > 0


@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize("rows,w_out", [(16, 4224), (64, 4224), (96, 4224), (64, 7296)])
def test_qkv_gemm_compiles(rows, w_out, tmp_path, monkeypatch):
    nki, to_np, _, _ = _make_sim_helpers()
    from nki.framework.compiled import StandaloneKernel

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.chdir(tmp_path)
    args = [torch.zeros(rows, 2560, dtype=torch.bfloat16), torch.zeros(2560, w_out, dtype=torch.bfloat16)]
    k = nki.jit(DWK.qsa_dec_qkv_gemm)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=False,
                                                   artifacts_dir=str(tmp_path), _executor=lambda *a, **kw: None)
    k[2](*[to_np(a) for a in args])
    mlir = (tmp_path / "module.mlir").read_text()
    assert mlir.count("oob_is_err=false") == 0
    assert mlir.count("oob_is_err=true") > 0
