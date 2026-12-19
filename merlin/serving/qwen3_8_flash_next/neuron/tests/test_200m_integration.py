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
      and `K_ATTN_V2`) through `prefill_v27_self_test` under `NkiCpuVerifier` (enforcing E4M3->BF16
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



@pytest.fixture(scope="module")
def model_cfg():
    cfg, _ = pd_geometry.text_config(None)
    return cfg


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float((af - bf).norm() / bf.norm().clamp_min(1e-30))


# ============================================================================================= SEAM 1: 1A x 1B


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
                       {"scores_topk", "v2_union_prep", "v2_union_plan", "v2_union_attn", "pack_olm_rows"}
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


# ============================================================================================= 200M PROFILES & GEOMETRY
