"""Cross-track integration tests for the 200M tok/$ campaign candidate (`agy/qwen-200m-v1`).

Covers all 3 cross-track seams + all 4 integrated `AGENTX_PD16_200M_*` deployment profiles:
  Seam 1 (Track 1A FP8 KV/comp + BF16 GDN SSM  x  Track 1B B16/B24 K=2/3/4 + P68 Decode Lookahead):
    - `qsa_decode_front_pd_nki.py` FP8 `comp_pool` (`nisa.activation(op=nl.copy)` E4M3->BF16 before `nc_transpose`)
      and PSUM bank sizing (`cb * GPB * L * 4 <= 512`) for ALL `L` variants including `l4` (K=3) and `l5` (K=4).
    - `gdn_layer.py` / `gdn_layer_nki.py` / `decode_pd.g1_gdn` chunked G1 decode (`B=24` -> 12+12, `B=32` -> 16+16)
      with `ssm_dtype=bf16` (fp32 recurrence + bf16 pool store), `g1_self_test` forwarding BOTH `tb` and `ssm_dtype`,
      and `gdn_layer_nki.py` `pdt` PSUM chunking at `L=5, B=16`.
    - `qsa_sharded.decode_self_test` (host-path draw/tol/regression + `front_pd_self_test` shape selection) and
      `decode_lookahead.self_test` with `kv_dtype="fp8"`, `comp_dtype="fp8"`, `gdn_ssm_dtype="bf16"`, `mtp_k=3`,
      `B=16` and `B=24`.
    - `pd16_job.parse_args` auto-resolving `--al-target` and `--al-band` for K=2 and K=3 200M profiles.
  Seam 2 (Track 1A FP8 KV/comp  x  QSA Prefill V2.7, the served prefill QSA):
    - The served V2.7 kernels (`qsa_prefill_v27_nki.py`, and V2's `K_SA_V2`, `K_B2_EMIT_V2`, `K_PREP_V2`, `K_PLAN_V2`
      plus plan 138's stq `K_ATTN_V2`) through `prefill_v27_self_test` under `NkiCpuVerifier` (enforcing E4M3->BF16
      before `nc_transpose`, native FP8 `nisa.memset`, native BF16 x FP8 `P@V`, no mixed arith+bitwise
      `tensor_scalar`, B01/B02/B07/B08/B14) on FP8 KV + FP8 comp (both single-shot `NL=2048` and streaming
      `NL=8192`).
    - Direct accuracy parity of `K_SA_V2 + K_B2_EMIT_V2 + K_PREP_V2 + K_ATTN_V2` with FP8 KV + FP8 comp against
      `qsa_union_pd.sparse_partials_ref`.
  Seam 3 (QSA Prefill V2.7  x  the v24 Prefill MoE, the served prefill pools' kernel set):
    - `PD_PREFILL_4C_MTP_FP8KV_T4096`: single-pass 262k back (no `h2` split), `moe_prefill_v2.check_regions` passing,
      no region mixing QSA front / back collectives with the MoE's, the served deployment passing `pd_geometry.check`
      with 0 diffs, and all 4 `AGENTX_PD16_200M_*` profiles passing it on their own prefill kernels.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import (
    config as cfg_mod,
    decode_lookahead as LA,
    decode_pd as DP,
    program as prog_mod,
)
from merlin.serving.qwen3_8_flash_next.neuron.ops import (
    gdn as G,
    gdn_layer as GL,
    moe_prefill_v2 as MV2,
    qsa as Q,
    qsa_decode_front_pd as FPD,
    qsa_prefill_v2 as V2,
    qsa_prefill_v27 as V27,
    qsa_sharded as QS,
    qsa_union_pd as UP,
)
from merlin.serving.qwen3_8_flash_next.neuron.tests._nki_cpu_verifier import make_v2_cpu_kernels, make_v27_cpu_kernels
from merlin.serving.qwen3_8_flash_next.service import pd16_job, pd_geometry, profiles as P

F8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
F32 = torch.float32
I32 = torch.int32
I64 = torch.int64

PROFILES_200M = (
    ("AGENTX_PD16_200M_B16_K2", "PD_DECODE_8C_B16_V2G_K2_FP8KV_LA", 16, (8, 16), 32, 2, 2.06, [1.85, 2.27]),
    ("AGENTX_PD16_200M_B16_K3", "PD_DECODE_8C_B16_V2G_K3_FP8KV_LA", 16, (8, 16), 32, 3, 2.32, [2.09, 2.55]),
    ("AGENTX_PD16_200M_B24_K2", "PD_DECODE_8C_B24_V2G_K2_FP8KV_LA", 24, (12, 24), 48, 2, 2.06, [1.85, 2.27]),
    ("AGENTX_PD16_200M_B24_K3", "PD_DECODE_8C_B24_V2G_K3_FP8KV_LA", 24, (16, 24), 48, 3, 2.32, [2.09, 2.55]),
)


@pytest.fixture(scope="module")
def model_cfg():
    cfg, _ = pd_geometry.text_config(None)
    return cfg


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float((af - bf).norm() / bf.norm().clamp_min(1e-30))


# ============================================================================================= SEAM 1: 1A x 1B
def test_seam1_qsa_decode_front_pd_fp8_comp_all_L_variants():
    """qsa_decode_front_pd_nki handles FP8 comp_pool (E4M3->BF16 before nc_transpose) for L=1,3,4,5 and PSUM fits."""
    src_path = Path(__file__).resolve().parents[1] / "ops" / "qsa_decode_front_pd_nki.py"
    src = src_path.read_text()
    tree = ast.parse(src)

    # Verify all 4 L entries + debug entries exist and route through _front -> _scores
    fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for L in (1, 3, 4, 5):
        assert f"qsa_dec_front_l{L}" in fn_names
        assert f"qsa_dec_front_l{L}_dbg" in fn_names
    assert "nl.float8_e4m3" in src
    assert "nisa.activation(dst=src_b_ring[k % CB_RING], op=nl.copy, data=bufs[k % nring])" in src
    assert "oob_mode.skip" not in src

    # Verify PSUM bank sizing (cb * GPB * L * 4 <= 512) and single-launch R<=128 front_chunks for B16/B24/B32
    for L in (1, 3, 4, 5):
        ncol = L * 4
        cb_max = 1 << (max(1, 512 // (8 * ncol)).bit_length() - 1)
        for C in (16384, 65536, 131072, 262144):
            NC = (C // 64) // 128
            cb = min(4, cb_max, NC)
            assert NC % cb == 0 and cb * 8 * ncol <= 512, (L, C, NC, cb)

    assert FPD.MAX_LAUNCH_ROWS == 128
    for B, k, want_chunks in (
        (16, 2, [(0, 48)]),
        (16, 3, [(0, 64)]),
        (24, 2, [(0, 72)]),
        (24, 3, [(0, 96)]),
        (32, 3, [(0, 128)]),
        (32, 4, [(0, 80), (80, 80)]),
    ):
        L = k + 1
        assert FPD.front_chunks(B * L, L) == want_chunks
        assert FPD.front_chunks(B, 1) == [(0, B)]
        FPD.configure_rows((B // 2, B), L)
        try:
            assert FPD.rows_per_seq(B * L) == L
            assert FPD.rows_per_seq(B) == 1
        finally:
            FPD.configure_rows((), None)

    # Verify PD_DECODE_8C_B24_V2G_K3_FP8KV_LA v2g_rows (single-launch T=768) + decode_shapes validation
    from merlin.serving.qwen3_8_flash_next.service import decode_shapes

    ecfg_b24 = cfg_mod.EngineConfig(**P.PROFILES["PD_DECODE_8C_B24_V2G_K3_FP8KV_LA"].engine_kwargs())
    lay_b24 = prog_mod.layout_of(ecfg_b24)
    G = ecfg_b24.dp if lay_b24.split else 1
    raw_dec = sorted({lay_b24.slice_rows(b * n) * G for b in ecfg_b24.decode_buckets for n in (ecfg_b24.mtp_k + 1, 1)})
    dec = sorted({DP.v2_launch_rows(T, v2g=False) for T in raw_dec})
    dec_v2g = sorted({DP.v2_launch_rows(T, v2g=True) for T in raw_dec})
    assert DP.V2G_MAX_T == 1024
    assert ecfg_b24.decode_buckets == (16, 24)  # the served ladder
    assert raw_dec == [128, 192, 512, 768]
    assert dec == [128, 192, 384, 512]
    assert dec_v2g == [128, 192, 512, 768]
    ds_chk = decode_shapes.check(P.PROFILES["AGENTX_PD16_200M_B24_K3"])
    assert ds_chk["key"] == [2, 262144, 64, 48000] and ds_chk["gap"] is None, ds_chk

    # Verify preserved integration fixes: 47d6e345 (_front_whole FP8 control) & 8fabda59 (bench_pd_decode f"{g}.{b}")
    qsa_sh_src = (Path(__file__).resolve().parents[1] / "ops" / "qsa_sharded.py").read_text()
    assert "def run_ctrl(q, k, pos_d, shard_d, tp_d):" in qsa_sh_src
    bench_dec_src = (Path(__file__).resolve().parents[1] / "bench" / "bench_pd_decode.py").read_text()
    assert 'uniform(seed, f"{g}.{b}", r.seq_len + j)' in bench_dec_src

    # Verify single-launch qsa_decode_attn (R <= 128) preserves FP8 KV in the Bp > 32 tlv_ring path!
    assert QS.ATTN_KERNEL_ROWS == 128
    assert QS._attn_launches(96) == [(0, 96, 96)]
    assert QS._attn_launches(128) == [(0, 128, 128)]
    dec_nki_src = (Path(__file__).resolve().parents[1] / "ops" / "qsa_sharded_decode_nki.py").read_text()
    assert "ATTN_MAX_BP = 64" in dec_nki_src
    assert "tlk_c = nl.ndarray((KPOOL * bn, HD), dtype=kdt, buffer=nl.sbuf)" in dec_nki_src
    assert "nisa.activation(dst=tlk_c_src, op=nl.copy, data=tlk_c)" in dec_nki_src
    assert "TLV = [nl.ndarray((KPOOL, HD), dtype=vdt, buffer=nl.sbuf) for _ in range(NB)]" in dec_nki_src


def test_seam1_qsa_front_pd_b24_k3_r96_fp8_comp_nki_sim(monkeypatch):
    """Real NKI simulator check of PD_DECODE_8C_B24_V2G_K3_FP8KV_LA front_pd_self_test: single-launch R=96 (L=4)
    and R=24 (L=1) with comp_dtype=float8_e4m3fn match today's chain BIT-FOR-BIT across both shards."""
    nki = pytest.importorskip("nki")
    import ml_dtypes
    import numpy as np

    from merlin.serving.qwen3_8_flash_next.neuron.ops import (
        qsa_decode_front_pd_nki as KF,
        qsa_decode_select_nki as DS,
        qsa_sharded_count_nki as KC,
        qsa_sharded_decode_nki as DK,
    )

    def _to_np(t):
        if isinstance(t, torch.Tensor):
            if t.dtype == BF16:
                return t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
            if t.dtype == F8:
                return t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3)
            return t.contiguous().numpy()
        return t

    def _to_torch(a):
        a = np.asarray(a)
        if a.dtype == ml_dtypes.bfloat16:
            return torch.from_numpy(a.view(np.uint16).copy()).view(BF16)
        if a.dtype == ml_dtypes.float8_e4m3:
            return torch.from_numpy(a.view(np.uint8).copy()).view(F8)
        return torch.from_numpy(np.ascontiguousarray(a))

    class _SimFP8:
        def __init__(self, kernel):
            self.k = nki.simulate(nki.jit(kernel))

        def __getitem__(self, grid):
            def call(*args):
                out = self.k[grid](*[_to_np(a) for a in args])
                return tuple(_to_torch(o) for o in out) if isinstance(out, (tuple, list)) else _to_torch(out)
            return call

    saved = (QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK)
    try:
        QS.configure(2, sink=True)
        FPD.configure_rows((12, 24), 4)  # PD_DECODE_8C_B24_V2G_K3_FP8KV_LA
        monkeypatch.setattr(FPD, "_KERNELS", {n: _SimFP8(getattr(KF, n)) for n in FPD.ENTRIES})
        monkeypatch.setattr(QS, "_DECODE_NKI", {
            "scores": _SimFP8(DK.qsa_decode_scores),
            "topkv": _SimFP8(DS.qsa_topk512v),
            "attn": _SimFP8(DK.qsa_decode_attn),
        })
        monkeypatch.setattr(QS, "_COUNT_NKI", {b: _SimFP8(KC.KERNELS[b]) for b in QS.NKI_GID_BITS})
        monkeypatch.setattr(Q, "_RADIX", Q._RADIX or object())

        # Engine passes rows=decode_self_test_rows((12, 24), 3)=64 and engine pools with comp_dtype=float8_e4m3fn
        pools = Q.new_cache(300, 1, dtype=F8, comp_dtype=F8)
        stats = FPD.front_pd_self_test(
            "cpu", n_local=2048, rows=QS.decode_self_test_rows((12, 24), 3),
            log=lambda *_: None, cache=pools, comp_dtype=F8,
        )
        assert pools["comp"].dtype == F8
        assert not any(bool(t.any()) for t in pools.values())
        for R in (96, 24):
            for s in (0, 1):
                key = f"R{R}_s{s}"
                assert key in stats, (key, stats)
                assert all(v is None for v in stats[key].values()), (key, stats[key])
    finally:
        FPD.configure_rows((), None)
        QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK = saved


def test_seam1_qsa_front_pd_b24_k3_r96_fp8_comp_host_standin(monkeypatch):
    """CPU-host stand-in test (always runs without nki): PD_DECODE_8C_B24_V2G_K3_FP8KV_LA front_pd_self_test runs
    single-launch R=96 (L=4) & R=24 (L=1) with comp_dtype=float8_e4m3fn against 2-chunk dev_old (64+32)."""
    saved = (QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK)
    kf_calls, ks_calls, old_chunks = [], [], []

    def _masked_host(q_idx, comp, lbt, positions, gid):
        R = q_idx.shape[0]
        NL = lbt.shape[-1] * QS.GPB
        ctx = Q.gather_context(comp, lbt.clamp(0, comp.shape[0] - 1).long())
        sc = Q.indexer_scores(q_idx[:, None], ctx)
        return QS._mask4(sc, positions.view(R, 1), gid[:NL])

    class _KFStandin:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, _prog):
            def run(q_idx, comp, lbt, gid_tab, pos):
                assert comp.dtype == F8, f"{self.name}: expected FP8 comp, got {comp.dtype}"
                R = q_idx.shape[0]
                kf_calls.append((self.name, R, comp.dtype))
                masked = _masked_host(q_idx, comp, lbt, pos, gid_tab)
                lv, li = QS._topk_stable_vi32(masked, QS.K_SEL)
                shard = int(gid_tab[0].item()) // QS.GPB
                cand = torch.stack([lv[:, 0], FPD.lgid_of(li[:, 0], shard)], dim=0)
                return (cand, masked[:, 0]) if self.name.endswith("_dbg") else cand
            return run

    class _KSStandin:
        def __init__(self, compact: bool = False):
            self.compact = compact

        def __getitem__(self, _prog):
            def run(cand, cand_all, pos, gid_tab):
                R = cand.shape[1]
                ks_calls.append(R)
                shard = int(gid_tab[0].item()) // QS.GPB
                s32 = torch.tensor([shard], dtype=I32)
                lv, lgid = cand[0].unsqueeze(1), cand[1].unsqueeze(1)
                ca = cand_all.view(QS.KV_SHARDS, 2, R, QS.K_SEL)
                cv = ca[:, 0].permute(1, 0, 2).reshape(R, 1, -1)
                cg = ca[:, 1].permute(1, 0, 2).reshape(R, 1, -1)
                thr, on, g_star = QS.count_threshold(cv, cg, QS._gid_bits(2048))
                gvalid = (lv > thr) | ((lv == thr) & on & (lgid <= g_star))
                li = FPD.local_of(lgid)
                p1 = pos.view(R, 1).to(I32) + 1
                og = torch.bitwise_right_shift(p1, 2)
                sh = QS.KV_SHARDS.bit_length() - 1
                og_local = torch.bitwise_and(torch.bitwise_right_shift(og, sh), -QS.GPB) + torch.bitwise_and(
                    og, QS.GPB - 1)
                own = torch.bitwise_and(torch.bitwise_right_shift(og, 3), QS.KV_SHARDS - 1) == s32.view(1, 1)
                tail = torch.where(own, torch.bitwise_and(p1, Q.RATIO - 1), 0)
                if not self.compact:
                    groups = torch.cat([torch.where(gvalid, li, 0), og_local[..., None]], dim=-1)
                    lim = torch.cat([gvalid.to(I32) * Q.RATIO, tail[..., None]], dim=-1)
                    slot = torch.arange(Q.RATIO, dtype=I32)
                    vmask = (slot < lim[..., None]).reshape(R, -1).to(BF16)
                    return groups[:, 0], vmask
                K = QS.K_SEL
                groups = torch.zeros(R, K + 1, dtype=I32)
                vmask = torch.zeros(R, (K + 1) * Q.RATIO, dtype=BF16)
                groups[:, K] = og_local[:, 0]
                slot = torch.arange(Q.RATIO, dtype=I32)
                vmask[:, K * Q.RATIO:] = (slot < tail[:, 0, None]).to(BF16)
                for r in range(R):
                    m = gvalid[r, 0]
                    nv = int(m.sum().item())
                    if nv > 0:
                        groups[r, :nv] = li[r, 0][m].to(I32)
                        vmask[r, :nv * Q.RATIO] = 1.0
                return groups, vmask
            return run

    def _old_masked(q_idx, comp, lbt, positions, gid, *, attn_impl="nki"):
        assert comp.dtype == F8 and q_idx.shape[0] <= QS.DECODE_KERNEL_ROWS and attn_impl == "nki_fast"
        old_chunks.append(q_idx.shape[0])
        return _masked_host(q_idx, comp, lbt, positions, gid)

    try:
        QS.configure(2, sink=True)
        FPD.configure_rows((12, 24), 4)  # PD_DECODE_8C_B24_V2G_K3_FP8KV_LA
        fake_kernels = {
            n: (_KSStandin(compact=("compact" in n))
                if n.startswith("qsa_dec_count_emit") else _KFStandin(n))
            for n in FPD.ENTRIES
        }
        monkeypatch.setattr(FPD, "_KERNELS", fake_kernels)
        monkeypatch.setattr(QS, "decode_masked_nki", _old_masked)
        monkeypatch.setattr(QS, "_topk_radix_vi32", lambda x, k, kernel="topkv": QS._topk_stable_vi32(x, k))
        monkeypatch.setattr(QS, "count_threshold_nki", QS.count_threshold)

        pools = Q.new_cache(300, 1, dtype=F8, comp_dtype=F8)
        stats = FPD.front_pd_self_test(
            "cpu", n_local=2048, rows=QS.decode_self_test_rows((12, 24), 3),
            log=lambda *_: None, cache=pools, comp_dtype=F8,
        )
        kf_l4 = FPD.select_kf_kernel_name(4, dbg=True)
        kf_l1 = FPD.select_kf_kernel_name(1, dbg=True)
        assert kf_calls == [
            (kf_l4, 96, F8), (kf_l4, 96, F8),
            (kf_l1, 24, F8), (kf_l1, 24, F8),
        ]
        assert ks_calls == [96, 96, 24, 24]
        assert old_chunks == [64, 32, 64, 32, 24, 24]
        assert not any(bool(t.any()) for t in pools.values())
        for R in (96, 24):
            for s in (0, 1):
                assert all(v is None for v in stats[f"R{R}_s{s}"].values()), (R, s, stats)
    finally:
        FPD.configure_rows((), None)
        QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK = saved


def test_seam1_gdn_g1_chunked_decode_bf16_ssm_and_pdt_psum(monkeypatch):
    """Chunked G1 decode (B=24 -> 12+12, B=32 -> 16+16) preserves BF16 SSM dtype, slot isolation, and L=5 PSUM safety."""
    dims = G.GDNDims(hidden=256, hk=4, hv=12, dk=128, dv=128)
    S_pool = 48
    C = dims.conv_dim

    for B, L, want_chunks in ((16, 3, [16]), (16, 4, [16]), (24, 3, [12, 12]), (24, 4, [12, 12]), (32, 4, [16, 16])):
        win, pend = DP.g1_new_pools(S_pool, dims, L, device="cpu", conv_dtype=F32)
        ssm = torch.randn(S_pool, dims.hv, 128, 128, dtype=BF16) * 0.05
        ssm_ref = ssm.clone()
        pend_ref = pend.clone()
        slots = list(range(1, B + 1))
        acc = [(i % (L + 1)) for i in range(B)]
        inp = DP.g1_inputs(slots, acc, B, L, S_pool)
        x = torch.randn(B * L, dims.hidden, dtype=BF16)

        calls = []

        def fake_bf16_ssm_core(xc, w, cv, sv, pd, sl, crd, cwr, sel):
            assert sv.dtype == BF16, f"expected BF16 ssm pool, got {sv.dtype}"
            cb = sl.shape[1]
            calls.append((cb, xc.shape[0], sv.dtype))
            # Simulate fp32 recurrence + bf16 pool store on this chunk's slots
            for j in range(cb):
                s_id = int(sl[0, j])
                s_f32 = sv[s_id].float() * 0.9 + float(s_id) * 1e-3
                sv[s_id] = s_f32.to(BF16)
                pd[s_id] = pd[s_id] + 1.0
            return (xc.float() * 0.5).to(BF16)

        y = DP.g1_gdn(x, {}, win, ssm, pend, inp["g1_slots"], inp["g1_crd"], inp["g1_cwr"], inp["g1_sel"],
                      L=L, core=fake_bf16_ssm_core)
        assert [c[0] for c in calls] == want_chunks, (B, L, calls)
        assert all(c[2] == BF16 for c in calls)
        assert ssm.dtype == BF16
        # Verify exact parity with independent per-chunk reference
        off = 0
        y_parts = []
        for cb in want_chunks:
            y_parts.append(fake_bf16_ssm_core(
                x[off * L:(off + cb) * L], {}, win.view(S_pool * (3 + L), C), ssm_ref.view(S_pool, -1), pend_ref,
                inp["g1_slots"][:, off:off + cb], inp["g1_crd"][:, off:off + cb],
                inp["g1_cwr"][:, off:off + cb], inp["g1_sel"][:, off * (L + 1):(off + cb) * (L + 1)],
            ))
            off += cb
        assert torch.equal(y, torch.cat(y_parts, 0))
        assert torch.equal(ssm, ssm_ref) and torch.equal(pend, pend_ref)
        # Untouched slots outside 1..B remain bitwise unchanged
        assert torch.equal(ssm[0], ssm_ref[0])
        if B + 1 < S_pool:
            assert torch.equal(ssm[B + 1:], ssm_ref[B + 1:])

    # Verify decode_pd.g1_self_test forwards BOTH min(g1_batch(B), g1_max_batch(L)) AND ssm_dtype=BF16
    seen = {}

    def spy_core_self_test(wh, d, dev, B, L, conv_dtype, ssm_dtype=F32, variant="g1", log=print):
        seen.update(B=B, L=L, conv_dtype=conv_dtype, ssm_dtype=ssm_dtype, variant=variant)
        return {"ok": True}

    monkeypatch.setattr(DP, "g1_host_weights", lambda w, d: {})
    monkeypatch.setattr(GL, "core_self_test", spy_core_self_test)
    DP.g1_self_test({}, dims, "cpu", B=24, L=4, conv_dtype=F32, ssm_dtype=BF16)
    assert seen == {"B": 16, "L": 4, "conv_dtype": F32, "ssm_dtype": BF16, "variant": "g1"}

    # Verify gdn_layer_nki.py PSUM fixes (pxt chunking + per-K-head pr_k staging for B=16 L=5) & B03 G1_TAGS + BF16 SSM
    gdn_src = (Path(__file__).resolve().parents[1] / "ops" / "gdn_layer_nki.py").read_text()
    assert "if NPR * Kp * B <= PSUM_F:" in gdn_src
    assert "pr_k = nl.ndarray((D, NPR, B), dtype=f32, buffer=nl.sbuf)" in gdn_src
    assert "ck = min(KH, (2 * PSUM_F) // NE)" in gdn_src
    assert "sdt = ssm_rows.dtype" in gdn_src
    assert {"g0", "g0b", "g1", "g1b", "g2", "g2b"} <= set(GL.G1_TAGS)
    assert [DP.g1_tag(i) for i in (0, 1, 2)] == ["g0", "g1", "g2"]
    assert [DP.g1_tag(i, 1) for i in (0, 1, 2)] == ["g0b", "g1b", "g2b"]


def test_seam1_qsa_decode_selftest_and_lookahead_fp8_k3_b16_b24():
    """qsa_sharded decode self-test helpers + decode_lookahead.self_test work with FP8 KV, BF16 SSM, K=3, B=16/24."""
    saved = (QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK)
    try:
        QS.configure(2, sink=True)
        # Verify decode_self_test_rows caps cleanly at DECODE_KERNEL_ROWS=64 for B16 K=3 (64) & B24 K=3 (96->64)
        assert QS.decode_self_test_rows((8, 16), 3) == 64
        assert QS.decode_self_test_rows((12, 24), 3) == 64
        assert QS.decode_self_test_rows((12, 24), 2) == 64

        # Verify FP8 comp + FP8 k/v pool fills, scores_tolerance, and regression_draw work at n_local=2048 (C=16384)
        n_local = 2048
        C = n_local * Q.RATIO * QS.KV_SHARDS
        NLB = C // QS.TOK_PER_SB
        nblk = 512
        cache = Q.new_cache(nblk, 1, dtype=F8, comp_dtype=F8)
        dv = {k: cache[k] for k in ("k", "v", "comp")}
        QS._fill_pools(dv)
        for name, t in dv.items():
            assert t.dtype == F8, (name, t.dtype)
            b = t.view(torch.uint8)
            assert not bool(((b & 0x78) == 0x78).any()), f"{name} contains Trainium Inf/NaN exponent-15 bytes"
        g = torch.Generator().manual_seed(QS.ATTN_SEED)
        lbt, pos, q_idx, q12 = QS._selftest_draw(g, nblk, 64, NLB, C)
        tol = QS.scores_tolerance(q_idx, dv["comp"], lbt)
        assert tol.shape == (64, 1, n_local) and bool(torch.isfinite(tol).all())
        q12_r, lbt_r, gr_r, va_r = QS.regression_draw(nblk, 24, n_local, nblk, comp=dv["comp"])
        assert q12_r.shape == (24, 12, Q.HEAD_DIM) and lbt_r.max() < nblk
    finally:
        QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK = saved

    # P68 decode_lookahead.self_test with FP8 KV + BF16 SSM + K=3 at B=16 and B=24!
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_decode_chain import _chain_oracle_engine

    for B, slots in ((16, 32), (24, 48)):
        eng = _chain_oracle_engine(3, chain=True)
        del eng._decode_inputs, eng._moe_live
        eng.ecfg.mtp_k = 3
        eng.ecfg.kv_dtype = "fp8"
        eng.ecfg.comp_dtype = "fp8"
        eng.ecfg.gdn_ssm_dtype = "bf16"
        eng.ecfg.num_blocks = 52000
        eng.ecfg.slots_per_request = 1
        eng.ecfg.num_slots = slots
        eng.ecfg.decode_buckets = (B // 2, B)
        for a in eng.state.allocs:
            a.free_slots = list(range(1, slots))
        rep = LA.self_test(eng, n_steps=8, quotas=(5, 40, 9), B=B, log=lambda *_: None)
        assert rep["passed"] and rep["steps"] == 8 and rep["B"] == B and rep["prep"]["prep_hit"] >= 1, rep


# ============================================================================================= SEAM 2: 1A x 2A+2B
@pytest.mark.parametrize("NL", [2048, 8192])
def test_seam2_qsa_prefill_v27_self_test_fp8_kv_and_comp(NL):
    """The served V2.7 kernels pass prefill_v27_self_test with FP8 E4M3 KV + FP8 E4M3 comp under NkiCpuVerifier."""
    saved = (QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK)
    try:
        QS.configure(2)
        stats_log: list = []
        kernels = make_v27_cpu_kernels(nprog=2, stats_log=stats_log)
        res = V27.prefill_v27_self_test("cpu", NL=NL, T=256, window=128, shard=1, kernels=kernels, strict=True,
                                        kv_dtype=F8, comp_dtype=F8, log=lambda *_: None)
        assert res["sa_bad"] == 0 and res["mrg_a2a_rel"] < 5e-3 and res["mrg_a2a_s_rel"] < 5e-3, res
        ran = {name for name, _ in stats_log}  # every kernel the bucket's self-test covers ran, invariants verified
        assert ran == ({"v2_scores_topk", "sel_to_gb", "masked_chunk"} if NL <= 2048 else
                       {"scores_topk", "v2_union_prep", "v2_union_plan", "v2_union_attn_stq", "pack_olm_rows"}
                       ) | {"pack_olm", "merge_gate_a2a", "merge_gate_a2a_scaled"}, ran
    finally:
        QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK = saved


def test_seam2_qsa_prefill_v2_fp8_against_sparse_partials_ref():
    """All 5 V2.6 kernels (K_SA_V2..K_ATTN_V2) on FP8 KV + FP8 comp (C=65536 streaming) match sparse_partials_ref."""
    saved = (QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK)
    try:
        QS.configure(2)
        torch.manual_seed(20261214)
        T, W, window = 256, 4, 64
        NL = 8192  # C = 65536 >= UNION_PD_MIN_C (32768): streaming CHUNK_G=4096, MAX_CH=2
        LB = NL // 8
        C = LB * QS.TOK_PER_SB
        NBLK = LB + 32
        shard = 1

        starts = [0, 2048, C // 2, C - window]
        positions = torch.cat([torch.arange(st, st + window, dtype=I32) for st in starts])
        seq_end = torch.tensor([starts[w] + (window // 2 if w == W - 1 else window) for w in range(W)], dtype=I32)
        lbt = torch.stack([(torch.arange(LB, dtype=I32) + w * 5) % (NBLK - 1) + 1 for w in range(W)], dim=0)

        q_idx = (torch.randn(T, 4, 128) * 0.5).to(BF16)
        comp = Q.to_pool_dtype(torch.randn(NBLK, 8, 128, dtype=BF16) * 0.5, F8)
        k_pool = Q.to_pool_dtype(torch.randn(NBLK, 32, 1, V2.D, dtype=BF16) * 0.3, F8)
        v_pool = Q.to_pool_dtype(torch.randn(NBLK, 32, 1, V2.D, dtype=BF16) * 0.3, F8)
        comp[0].zero_()
        k_pool[0].zero_()
        v_pool[0].zero_()
        q12 = (torch.randn(T, V2.HQ, V2.D) * 0.5).to(BF16)

        kernels = make_v2_cpu_kernels(nprog=2)
        lbt_col = V2.build_lbt_col(lbt)
        aux0, nch0 = V2.build_front_v2_aux(positions, seq_end, torch.tensor([0]), NL, W)
        aux1, nch1 = V2.build_front_v2_aux(positions, seq_end, torch.tensor([1]), NL, W)

        # Front V2 (K_SA_V2 + K_B2_EMIT_V2) across both KV heads & shards -> sel_gid [T, 512]
        sel_parts = []
        for h in range(2):
            ro_h = torch.tensor([[h * (T // 2)]], dtype=I32)
            wo_h = torch.tensor([[(h * (T // 2)) // window]], dtype=I32)
            c0 = kernels["scores_topk"](q_idx.reshape(T, 512), comp, lbt_col, aux0, ro_h, wo_h, nch0)
            c1 = kernels["scores_topk"](q_idx.reshape(T, 512), comp, lbt_col, aux1, ro_h, wo_h, nch1)
            ca = torch.cat([c0.reshape(T, V2.TOPK), c1.reshape(T, V2.TOPK)], dim=0)
            for s_ in range(2):
                sel_parts.append(kernels["count_emit"](ca, torch.tensor([[s_ * (T // 4)]], dtype=I32)))
        sel_gid = torch.cat(sel_parts, dim=0)

        # Back V2 (K_PREP_V2 + K_ATTN_V2)
        o_v2, m_v2, l_v2 = V2.union_kernel_outputs_v2(
            q12, k_pool, v_pool, lbt, positions, seq_end, sel_gid.unsqueeze(0),
            torch.tensor([shard], dtype=I64), W, kernels=kernels,
        )
        o_got = V2.v2_real_rows(o_v2.view(-1, V2.HQ, V2.D), T, W)
        m_got = V2.v2_real_rows(m_v2.view(-1, V2.HQ), T, W)
        l_got = V2.v2_real_rows(l_v2.view(-1, V2.HQ), T, W)

        # Build equivalent dense group bias [T, NL] from sel_gid and compare window-by-window vs sparse_partials_ref!
        gb = torch.full((T, NL), V2.NEG, dtype=BF16)
        for r in range(T):
            for g in sel_gid[r].tolist():
                if g >= 0 and ((g >> 3) & 1) == shard:
                    lg = ((g >> 4) << 3) | (g & 7)
                    if lg < NL:
                        gb[r, lg] = 0.0

        for w in range(W):
            rs = slice(w * window, (w + 1) * window)
            se_w = int(seq_end[w].item())
            real_mask = positions[rs] < se_w
            Kf = k_pool[lbt[w].long()].reshape(-1, V2.D).float()
            Vf = v_pool[lbt[w].long()].reshape(-1, V2.D).float()
            m_ref, l_ref, o_ref = UP.sparse_partials_ref(
                q12[rs], Kf, Vf, gb[rs], positions[rs], torch.tensor([shard], dtype=I64), 2,
            )
            valid = real_mask[:, None] & (l_ref > 0)
            assert bool(valid.any())
            assert float((m_got[rs][valid] - m_ref[valid]).abs().max()) < 1e-3
            assert float(((l_got[rs][valid] - l_ref[valid]).abs() / l_ref[valid].clamp_min(1e-6)).max()) < 5e-3
            on_got = o_got[rs] / l_got[rs].clamp_min(1e-30)[..., None]
            on_ref = o_ref / l_ref.clamp_min(1e-30)[..., None]
            assert _rel_l2(on_got[valid], on_ref[valid]) < 5e-3
            # Padded rows in last window must have zero l and zero o
            if bool((~real_mask).any()):
                assert float(l_got[rs][~real_mask].abs().max()) == 0.0
                assert float(o_got[rs][~real_mask].abs().max()) == 0.0
    finally:
        QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK = saved


# ============================================================================================= SEAM 3: V2.7 x v24 MoE
def test_seam3_served_prefill_qsa_v27_plus_moe_v24_program(model_cfg):
    """The served prefill pools (PD_PREFILL_4C_MTP_FP8KV_T4096: QSA prefill V2.7 + the v24 prefill MoE on FP8 KV /
    comp and BF16 GDN state, region granularity "gdn_layer") build single-pass 262k programs (no 2-half split back)
    that pass moe_prefill_v2.check_regions, never mix QSA front / back collectives with the MoE's in a region, and
    run each MoE block's packet all-gather before its experts and its reduce-scatter after, the packet dead before
    the reduce-scatter (B05); the served deployment passes pd_geometry with 0 diffs."""
    prof = P.PROFILES["PD_PREFILL_4C_MTP_FP8KV_T4096"]
    ecfg = cfg_mod.EngineConfig(**prof.engine_kwargs())
    assert ecfg.kv_dtype == "fp8" and ecfg.comp_dtype == "fp8" and ecfg.gdn_ssm_dtype == "bf16"
    imp = ecfg.impls
    assert (imp["qsa_front"], imp["qsa_back"], imp["qsa_prefill_attn"]) == ("chunk_v27", "chunk_v27", "union_v27")
    assert imp["moe_routed"] == MV2.IMPL_V24 and MV2.uses(ecfg) and ecfg.granularity == "gdn_layer"

    w = pd_geometry.meta_weights(ecfg, model_cfg)
    with pd_geometry._engine_shards(ecfg):
        st_pre = prog_mod.build_stages(ecfg, model_cfg, w, "prefill", 1, split_back=False)
        regs_pre = prog_mod.group_regions(st_pre, ecfg.granularity_for("prefill"), ("next_ids", "L47.out"))
        st_mtp = prog_mod.build_mtp_stages(ecfg, model_cfg, w, "mtp_prefill", split_back=False)
        regs_mtp = prog_mod.group_regions(st_mtp, ecfg.granularity_for("mtp_prefill"), ("mtp.next_ids",))
        st_fo = prog_mod.build_mtp_stages(ecfg, model_cfg, w, "mtp_prefill", split_back=False, front_only=True)
        regs_fo = prog_mod.group_regions(st_fo, ecfg.granularity_for("mtp_prefill"), ("mtp.next_ids",))
    for regs in (regs_pre, regs_mtp, regs_fo):
        MV2.check_regions(regs)
    assert not any("h0" in s.name or "h1" in s.name for s in st_pre + st_mtp)
    assert not DP.uses_v2_layout(ecfg)  # the prefill MoE reads the native r1 weight layout (not decode's v2 layout)
    n_moe = 0
    for r in regs_pre + regs_mtp:
        kinds = [s.kind for s in r.stages]
        has_qsa_front = any(k.endswith("_front") for k in kinds)
        has_qsa_back = any(k.endswith("_back") for k in kinds)
        has_moe = any(s.name.endswith(".moe.experts") for s in r.stages)
        assert int(has_qsa_front) + int(has_qsa_back) + int(has_moe) <= 1, (r.name, kinds)
        if has_moe:  # the block's own collectives (a "gdn_layer" region also holds its GDN mixer's all-gather)
            n_moe += 1
            ag_idx = [i for i, s in enumerate(r.stages) if s.kind == "all_gather" and ".moe." in s.name]
            rs_idx = [i for i, s in enumerate(r.stages) if s.kind == "reduce_scatter" and ".moe." in s.name]
            exp_idx = [i for i, s in enumerate(r.stages) if s.name.endswith(".moe.experts")]
            assert len(ag_idx) == 1 and len(rs_idx) == 1 and len(exp_idx) == 1, r.name
            assert ag_idx[0] < exp_idx[0] < rs_idx[0], r.name
            pkt_name = r.stages[ag_idx[0]].writes[0]
            for s in r.stages[rs_idx[0]:]:
                assert pkt_name not in s.reads, f"B05 hazard: {pkt_name} read after RS in {s.name}"
    assert n_moe == 49  # 48 layers + MTP, one MoE block per region
    res = pd_geometry.check("AGENTX_PD16_200M_B24_K3_T4096")
    assert res["status"] == "pass" and res["diff"] == [], res
    assert res["programs"]["prefill0"]["errors"] == 0 and res["programs"]["prefill0"]["built"] == 3


# ============================================================================================= 200M PROFILES & GEOMETRY
@pytest.mark.parametrize("dep_name,dec_name,B,buckets,slots,k,al,band", PROFILES_200M)
def test_200m_profiles_geometry_and_invariants(dep_name, dec_name, B, buckets, slots, k, al, band):
    """All 4 AGENTX_PD16_200M_* profiles pass pd_geometry and meet HBM/AL/CLI invariants."""
    dep = P.PROFILES[dep_name]
    dec = P.PROFILES[dec_name]
    assert dep.bench_concurrency == 256
    assert dep.draft_tokens == k and dep.mtp_al == pytest.approx(al)
    assert dec.decode_buckets == buckets and dec.max_num_seqs == B and dec.num_slots == slots
    want_blks = 48000 if B >= 24 else 52000
    assert dec.num_blocks == want_blks and dec.kv_tokens_per_group == (want_blks - 1) * 2 * 32
    assert dec.kv_dtype == "fp8" and dec.comp_dtype == "fp8" and dec.gdn_ssm_dtype == "bf16"
    # the B24 K3 pool carries E2E11b j754's chain (block12_fast0); the others keep the profile default
    assert dec.decode_moe == "fused_decode_v2g" and dec.decode_chain == (
        "block12_fast0" if dec_name == "PD_DECODE_8C_B24_V2G_K3_FP8KV_LA" else "block")

    # HBM check: FP8 KV (52000 blocks x 252,928 B = 13.152 GB) + BF16 SSM (slots x 14.16 MB) < baseline 14.085 GB
    kv_gb = dec.num_blocks * 252928 / 1e9
    ssm_gb = dec.num_slots * 14.16 / 1e3
    assert kv_gb + ssm_gb < 14.0, f"{dec_name}: KV+SSM {kv_gb + ssm_gb:.3f} GB exceeds budget"

    # pd_geometry gate: 0 diffs, 0 program errors; the window path's 262k bucket adds the 2-half split back programs
    res = pd_geometry.check(dep_name)
    assert res["status"] == "pass" and res["diff"] == [], res
    assert res["programs"]["prefill0"]["errors"] == 0 and res["programs"]["decode"]["errors"] == 0
    assert res["programs"]["prefill0"]["built"] == 5 and res["programs"]["prefill0"]["regions"] == 324

    # pd16_job CLI resolves --al-target and --al-band automatically from the profile
    args = pd16_job.parse_args(["--out", "/tmp/unused", "--profile", dep_name])
    assert args.al_target == pytest.approx(al)
    assert args.al_band == band
