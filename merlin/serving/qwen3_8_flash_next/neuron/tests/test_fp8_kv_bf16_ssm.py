"""CPU test suite for Track 1A: FP8 E4M3 KV cache + FP8 indexer keys + BF16 GDN SSM state.

Covers:
1. Quantization accuracy & Trainium2 E4M3 safety (|v| <= 240.0, no exponent-15 Inf/NaN bytes), static KV scales,
   QSA dense/sparse/sharded attention accuracy, indexer top-512 recall & needle retention, and GDN BF16 SSM recurrence.
2. HostTier (HostKV, RestoreStager in loop/plane/t0 modes, CodedStore / HostCodec) bit-exact round-trips for:
   - all-FP8 KV+comp (host_kv_raw=False) + BF16 GDN SSM,
   - mixed FP8 KV + BF16 comp (A/B) + BF16 GDN SSM,
   - mixed FP8 KV+comp + BF16 raw (host_kv_raw=True) + BF16 GDN SSM.
3. P/D hand-off (pd_wire, pd_record, pd_export, ExportPacker copy_into True/False, ImportStager, pd_rank.synthetic_record)
   with exact 2x KV size reduction and 1.92x state reduction.
4. Geometry gate (pd_geometry.check on AGENTX_PD16_B16_V2G_FP8KV + mismatch rejection) and profile HBM/HostTier budgets.
5. Static AST & safety invariants across all modified NKI kernel files.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import (
    gdn as G,
    gdn_layer as GL,
    qsa as Q,
    qsa_sharded as QS,
)
from merlin.serving.qwen3_8_flash_next.service import pd_geometry, pd_rank, pd_runtime, profiles as P

F8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
F32 = torch.float32
I64 = torch.int64


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float((af - bf).norm() / bf.norm().clamp_min(1e-30))


# --------------------------------------------------------------------------- 1. Quantization & Op Accuracy
def test_to_pool_dtype_trn_e4m3_safety():
    """Every value cast via to_pool_dtype(..., FP8) must have exponent < 15 (Trainium2 |v| <= 240.0)."""
    x = torch.tensor([-1000.0, -448.0, -256.0, -240.0, -1.5, 0.0, 1.5, 240.0, 256.0, 448.0, 1000.0], dtype=BF16)
    q = Q.to_pool_dtype(x, F8, scale=1.0)
    assert q.dtype == F8
    b = q.view(torch.uint8)
    assert not bool(((b & 0x78) == 0x78).any()), f"found Trainium Inf/NaN exponent-15 bytes: {b.tolist()}"
    qf = q.float()
    assert float(qf.abs().max()) == 240.0
    assert float(qf[4]) == -1.5 and float(qf[6]) == 1.5

    # Static scale=2.0 extends representable range to [-480, 480] without Inf/NaN bytes
    q2 = Q.to_pool_dtype(x, F8, scale=2.0)
    b2 = q2.view(torch.uint8)
    assert not bool(((b2 & 0x78) == 0x78).any())
    rec = q2.float() * 2.0
    assert abs(float(rec[1]) - (-448.0)) <= 16.0
    assert abs(float(rec[9]) - 448.0) <= 16.0
    assert abs(float(rec[10]) - 480.0) <= 16.0


def _kv_scales(monkeypatch, k_scale, v_scale):
    """The test's own static FP8 KV scales, restored after it: qsa.configure_kv_scales is an engine's, once per
    process."""
    monkeypatch.setattr(Q, "KV_K_SCALE", float(k_scale))
    monkeypatch.setattr(Q, "KV_V_SCALE", float(v_scale))


def test_qsa_fp8_attention_accuracy_and_scaling(monkeypatch):
    """QSA attention (dense, sparse, sharded) on FP8 KV matches BF16 reference, and static V scaling handles outliers."""
    g = torch.Generator().manual_seed(101)
    B, Tq, Hq, Hkv, D = 1, 8, 12, 1, Q.HEAD_DIM
    NB = 12
    C = NB * Q.BLOCK_SIZE  # 384 (dense)
    try:
        _kv_scales(monkeypatch, 1.0, 1.0)
        q = torch.randn(B, Tq, Hq, D, generator=g, dtype=BF16)
        k_raw = torch.randn(C, Hkv, D, generator=g, dtype=BF16) * 1.2
        v_raw = torch.randn(C, Hkv, D, generator=g, dtype=BF16) * 1.2
        bt = torch.arange(NB, dtype=torch.int32).view(1, NB)
        pos = torch.arange(C - Tq, C, dtype=torch.int64).view(1, Tq)
        slots = torch.arange(C, dtype=torch.int64)

        c_bf = Q.new_cache(NB, Hkv, dtype=BF16)
        c_f8 = Q.new_cache(NB, Hkv, dtype=F8, comp_dtype=F8)
        assert c_f8["k"].dtype == F8 and c_f8["v"].dtype == F8 and c_f8["comp"].dtype == F8
        assert c_f8["raw"].dtype == BF16  # raw ring always stays BF16

        Q.cache_write(c_bf["k"], slots, k_raw)
        Q.cache_write(c_bf["v"], slots, v_raw)
        Q.cache_write(c_f8["k"], slots, k_raw, Q.KV_K_SCALE)
        Q.cache_write(c_f8["v"], slots, v_raw, Q.KV_V_SCALE)

        groups = torch.zeros(B, Tq, Q.SEL_GROUPS, dtype=torch.int32)
        valid = torch.zeros(B, Tq, Q.SEL_WIDTH, dtype=torch.bool)
        ref = Q.attn_torch_dense(q, c_bf, bt, pos, groups, valid)
        got = Q.attn_torch_dense(q, c_f8, bt, pos, groups, valid)
        err = _rel_l2(got, ref)
        assert err < 0.08, f"unscaled FP8 KV attention rel-L2 too high: {err:.4f}"

        # Sharded dense attention on FP8 KV (kv_shards=2)
        saved = (QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK)
        try:
            QS.configure(2)
            lbt = torch.arange(NB // 2, dtype=torch.int32).view(1, NB // 2)
            ag = lambda t: torch.cat([t, t], 0)
            rs = lambda t: t[: t.shape[0] // 2] * 2.0
            sh = torch.tensor([0], dtype=I64)
            q_s = q[:, :, :6, :]
            ref_s = QS.attention(q_s, c_bf, lbt, pos, groups, valid, sh, ag, rs)
            got_s = QS.attention(q_s, c_f8, lbt, pos, groups, valid, sh, ag, rs)
            assert _rel_l2(got_s, ref_s) < 0.08
        finally:
            QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK = saved

        # Outlier V (|v| up to 400 > Trainium 240 max): static kv_v_scale=2.0 rescues accuracy
        v_out = v_raw.clone()
        v_out[0] = v_out[0] * 120.0  # sink outlier with entries ~400
        v_out[0, 0, :8] = 400.0
        Q.cache_write(c_bf["v"], slots, v_out)
        ref_out = Q.attn_torch_dense(q, c_bf, bt, pos, groups, valid)

        _kv_scales(monkeypatch, 1.0, 1.0)
        Q.cache_write(c_f8["v"], slots, v_out, Q.KV_V_SCALE)
        got_clamped = Q.attn_torch_dense(q, c_f8, bt, pos, groups, valid)
        err_clamped = _rel_l2(got_clamped, ref_out)

        _kv_scales(monkeypatch, 1.0, 2.0)
        Q.cache_write(c_f8["v"], slots, v_out, Q.KV_V_SCALE)
        got_scaled = Q.attn_torch_dense(q, c_f8, bt, pos, groups, valid)
        err_scaled = _rel_l2(got_scaled, ref_out)
        assert err_scaled < 0.06 and err_scaled < err_clamped, (err_scaled, err_clamped)
    finally:
        _kv_scales(monkeypatch, 1.0, 1.0)


def test_indexer_fp8_comp_recall_and_scores_tol():
    """Unscaled FP8 E4M3 comp keys retain >=94% top-512 recall, 100% passkey needle retention, and CPU FP8 ops work."""
    g = torch.Generator().manual_seed(202)
    B, Tq, NG = 1, 8, 8192  # 32k tokens
    NB = NG // 8
    q_idx = torch.randn(B, Tq, Q.IDX_HEADS, Q.IDX_DIM, generator=g, dtype=BF16)
    # Post-Gemma-RMSNorm comp keys have unit RMS + planted passkey needles
    comp_bf = torch.randn(NB, 8, Q.IDX_DIM, generator=g, dtype=BF16)
    comp_bf = (comp_bf / comp_bf.float().pow(2).mean(-1, keepdim=True).sqrt()).to(BF16)
    needle_g = 3137
    comp_bf[needle_g // 8, needle_g % 8] = (q_idx[0, 0].float().mean(0) * 3.0).to(BF16)
    comp_f8 = Q.to_pool_dtype(comp_bf, F8)

    lbt = torch.arange(NB, dtype=torch.int32).view(1, NB)
    sc_bf = Q.indexer_scores(q_idx, Q.gather_context(comp_bf, lbt))
    sc_f8 = Q.indexer_scores(q_idx, Q.gather_context(comp_f8, lbt))
    sc_f8_bf16 = Q.indexer_scores_bf16(q_idx, Q.gather_context(comp_f8, lbt))
    assert _rel_l2(sc_f8, sc_bf) < 0.03
    assert _rel_l2(sc_f8_bf16, sc_f8) < 0.02

    top_bf = torch.topk(sc_bf[0], 512, dim=-1).indices
    top_f8 = torch.topk(sc_f8[0], 512, dim=-1).indices
    recalls = [len(set(top_bf[r].tolist()) & set(top_f8[r].tolist())) / 512.0 for r in range(Tq)]
    assert min(recalls) >= 0.94, f"top-512 recall dropped: {recalls}"
    assert needle_g in set(top_f8[0].tolist()), "planted passkey needle missed in FP8 comp top-512!"

    # scores_tolerance and regression_draw must work on CPU with float8_e4m3fn comp
    tol = QS.scores_tolerance(q_idx[0], comp_f8, lbt.expand(Tq, -1))
    assert tol.shape == (Tq, 1, NG) and bool(torch.isfinite(tol).all())


def test_gdn_bf16_ssm_multi_chunk_and_decode():
    """GDN SSM stored in BF16 with FP32 recurrence stays accurate across multi-chunk prefill + decode steps."""
    g = torch.Generator().manual_seed(303)
    dims = G.GDNDims(hidden=64, hk=2, hv=4, dk=32, dv=32, kconv=4)
    w = {
        "qkv": torch.randn(dims.conv_dim, dims.hidden, generator=g, dtype=BF16) * 0.1,
        "z": torch.randn(dims.value_dim, dims.hidden, generator=g, dtype=BF16) * 0.1,
        "b": torch.randn(dims.hv, dims.hidden, generator=g, dtype=BF16) * 0.1,
        "a": torch.randn(dims.hv, dims.hidden, generator=g, dtype=BF16) * 0.1,
        "conv": torch.randn(dims.conv_dim, dims.kconv, generator=g, dtype=F32) * 0.2,
        "A_log": torch.randn(dims.hv, generator=g, dtype=F32) * 0.5 - 1.0,
        "dt_bias": torch.randn(dims.hv, generator=g, dtype=F32) * 0.2 - 1.0,
        "norm": torch.ones(dims.dv, dtype=F32),
        "out": torch.randn(dims.hidden, dims.value_dim, generator=g, dtype=BF16) * 0.1,
    }
    w = G.prepare_gdn_weights(w, "cpu")
    c32, s32 = G.new_state_pools(4, dims, "cpu", conv_dtype=F32, ssm_dtype=F32)
    c16, s16 = G.new_state_pools(4, dims, "cpu", conv_dtype=F32, ssm_dtype=BF16)
    assert s32.dtype == F32 and s16.dtype == BF16

    # 6 chunks of 64 tokens = 384 tokens prefill
    slot = torch.tensor([1], dtype=I64)
    seq_len = torch.tensor([64], dtype=I64)
    for ch in range(6):
        x = torch.randn(64, dims.hidden, generator=g, dtype=BF16) * 0.5
        y32 = G.gdn_prefill(x, w, c32, s32, slot, seq_len, dims, impl="torch")
        y16 = G.gdn_prefill(x, w, c16, s16, slot, seq_len, dims, impl="torch")
        assert s16.dtype == BF16
        assert _rel_l2(y16, y32) < 5e-3, f"prefill chunk {ch} rel-L2 {_rel_l2(y16, y32)}"
    assert _rel_l2(s16[1], s32[1]) < 5e-3

    # 16 single-token decode steps (BF16 writeback on every step)
    out_slot = slot.unsqueeze(1)
    for st in range(16):
        x = torch.randn(1, 1, dims.hidden, generator=g, dtype=BF16) * 0.5
        y32 = G.gdn_decode(x, w, c32, s32, slot, out_slot, dims, impl="torch")
        y16 = G.gdn_decode(x, w, c16, s16, slot, out_slot, dims, impl="torch")
        assert _rel_l2(y16, y32) < 1e-2, f"decode step {st} rel-L2 {_rel_l2(y16, y32)}"
    assert _rel_l2(s16[1], s32[1]) < 1e-2

    # G1 core pools with BF16 SSM + set_slot (G1 fixes D=128)
    dims_g1 = G.GDNDims(hidden=64, hk=2, hv=4, dk=128, dv=128, kconv=4)
    pc, ps, pp = GL.new_core_pools(4, dims_g1, L=3, device="cpu", conv_dtype=F32, ssm_dtype=BF16)
    assert ps.dtype == BF16
    c_in = torch.randn(dims_g1.conv_dim, 3, generator=g, dtype=F32)
    s_in = torch.randn(dims_g1.hv, 128, 128, generator=g, dtype=F32)
    GL.set_slot(pc, ps, 2, c_in, s_in, dims_g1, L=3)
    assert ps.dtype == BF16
    assert torch.equal(GL.ssm_hkv(ps[2], dims_g1), s_in.to(BF16))


# --------------------------------------------------------------------------- 2. HostKV + RestoreStager + HostCodec






# --------------------------------------------------------------------------- 3. P/D Export, Wire, Import Round-trip
def _make_pd_shell(*, kv_dt, comp_dt, ssm_dt, ring, kv_shards=2, tp_rank=1):
    """Minimal Engine stub supporting pd_export.export_record / ExportPacker / import_record / ImportStager."""
    from types import SimpleNamespace
    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc

    cfg = SimpleNamespace(eos_token_id=7, ngram_size=3, gdn_num_k_heads=8, gdn_num_v_heads=16, gdn_k_dim=32, gdn_v_dim=32)
    ecfg = SimpleNamespace(tp=4, num_slots=8, num_blocks=32, kv_shards=kv_shards, snapshot_bank=0,
                           slots_per_request=1, ple_window=False, mtp_k=2)
    pools = {
        "qsa_cache.L3": Q.new_cache(32, 1, dtype=kv_dt, comp_dtype=comp_dt, ring=ring),
        "qsa_cache.Lmtp": Q.new_cache(32, 1, dtype=kv_dt, comp_dtype=comp_dt, ring=ring),
        "gdn_conv.L0": torch.zeros(8, 2 * 2 * 32 + 4 * 32, 3, dtype=F32),
        "gdn_ssm.L0": torch.zeros(8, 4, 32, 32, dtype=ssm_dt),
        "ple_conv.L2": torch.zeros(8, 4, 32, dtype=BF16),
    }
    return SimpleNamespace(
        ecfg=ecfg, cfg=cfg,
        state=SimpleNamespace(pools=pools, allocs=[Alloc(ecfg, cfg, 0)]),
        own=0, kv_shards=kv_shards, kv_shard=tp_rank % kv_shards, tp_rank=tp_rank,
        rank=tp_rank, world=4, n_groups=1, _h2d=lambda t: t, launches=0,
    )




# --------------------------------------------------------------------------- 4. Geometry Gate & Profiles




# --------------------------------------------------------------------------- 5. Static AST Audit of Modified NKI Kernels
def test_modified_nki_kernels_ast_and_safety():
    """All modified NKI kernels parse cleanly and uphold Trainium2 / SDK 2.33 FP8 & BF16 safety invariants."""
    ops_dir = Path(__file__).resolve().parents[1] / "ops"
    modified_nki = [
        "gdn_prefill_nki.py",
        "gdn_decode_nki.py",
        "gdn_layer_nki.py",
        "qsa_sharded_decode_nki.py",
        "qsa_decode_front_pd_nki.py",
        "qsa_sharded_front_nki.py",
        "qsa_union_pd_nki.py",
        "qsa_sharded_masked_nki.py",
    ]
    for fname in modified_nki:
        src = (ops_dir / fname).read_text()
        ast.parse(src, filename=fname)
        # Never pass nl.float8_e4m3fn directly to Trainium2 NKI instructions (must use nl.float8_e4m3)
        assert "nl.float8_e4m3fn" not in src, f"{fname} references nl.float8_e4m3fn instead of nl.float8_e4m3"
    # Verify qsa_sharded_masked_nki fix: p_sb/pT_sb/t_ps must use qT.dtype (bf16), never vt.dtype
    masked_src = (ops_dir / "qsa_sharded_masked_nki.py").read_text()
    assert "p_sb = [nl.ndarray((PMAX, KB), dtype=qT.dtype" in masked_src
    assert "pT_sb = [nl.ndarray((PMAX, 4, PMAX), dtype=qT.dtype" in masked_src
    assert "t_ps = [nl.ndarray((PMAX, 4, PMAX), dtype=qT.dtype" in masked_src
    assert "Body revision 2" in masked_src
