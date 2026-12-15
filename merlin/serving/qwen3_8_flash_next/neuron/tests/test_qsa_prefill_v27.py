"""Comprehensive CPU & real `nki.simulate` verification suite for Clean-Slate V2.7 QSA Prefill (`qsa_prefill_v27*.py`).

Executes ALL 10 new V2.7 NKI kernels (plus `K_B2_EMIT_V2`) across LNC2 programs (`pid = 0, 1`) via `_nki_cpu_verifier`
and real `nki.simulate` (when `nki` is installed), enforcing Neuron SDK 2.33 invariants (B01, B02, B03, B07, B08, B14,
zero loop-internal SBUF allocs, pure-BF16 weight contract) and verifying exact numerical parity against pure-PyTorch
oracles, `qsa_union_pd.sparse_partials_ref`, and unsharded `qsa.qsa_prefill`:
  1. `K_SA_V27`: short-context zero-fallback fast path (`first512_ids` exact `8*p + j` order), dynamic power-of-2
     `n_topk in {4096, 8192, 16384, 32768}` at `262k` (both BF16 & FP8 `comp`), tie-free radix-4 skip (0 trips),
     in-candidate exact ties (1 trip, 0 fallback), and >512-way bf16-tie synced fallback.
  2. `C = 16384` fast back: `qsa_pf_sel_to_gb_s2` bitwise vs oracle + `qsa_pf_masked_chunk_s2` (BF16 & FP8 KV pools).
  3. `TR = 32` fused `K_PREP_PLAN_V27` + `K_ATTN_V27`: `NL in {2048, 8192, 16384, 32768}` (incl. `262k:82k`
     `n_halves=1` vs `262k:262k` `n_halves=2`, FP8 KV, pad-row bitwise invariance, all-pad 0-trip tile pair, 100%
     density `NL=2048` disjoint sink slot, and extreme `u = 5120 > 4096` overflow fallback!).
  4. Fused LNC2 prefill merge+gate: `qsa_pf_pack_olm_s2` + `qsa_pf_merge_gate_{a2a,ag1}[_scaled]_s2` vs fp32 oracle
     (incl. bitwise `a2a == ag1` and empty-row zero safety).
  5. End-to-end 4-rank TP4 (`kv_shards = 2`) `prefill_front_v27 + prefill_back_v27` (`C=16k` masked_chunk + `C=65k`
     `TR=32` union, `a2a` & `ag1`, `fused_idx_gemm=False/True`) vs unsharded `qsa.qsa_prefill`.
  6. Static AST SDK 2.33 invariants + real `nki.simulate` over all 10 V2.7 kernels + overflow fallback.
"""

from __future__ import annotations

import ast
import os
import threading
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron import nki_cache_key
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v2 as V2
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v27 as V27
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
from merlin.serving.qwen3_8_flash_next.neuron.tests._nki_cpu_verifier import (
    load_v27_nki_module,
    make_v27_cpu_kernels,
)

if torch.get_num_threads() > 2:
    torch.set_num_threads(2)


@pytest.fixture(autouse=True)
def _ks2_layout():
    """Run all V2.7 tests under PD_PREFILL_4C's kv_shards = 2 layout and restore on teardown."""
    prev = SH.KV_SHARDS
    SH.configure(2)
    try:
        yield
    finally:
        SH.configure(prev)


class ThreadGroup:
    """In-process collective group supporting `all_gather`, `reduce_scatter`, and `all_to_all`."""

    def __init__(self, n: int):
        self.n = n
        self.bar = threading.Barrier(n)
        self.buf = [None] * n

    def all_gather(self, rank: int, x: torch.Tensor) -> torch.Tensor:
        self.buf[rank] = x.clone()
        self.bar.wait()
        out = torch.cat([self.buf[i] for i in range(self.n)], dim=0)
        self.bar.wait()
        return out

    def reduce_scatter(self, rank: int, x: torch.Tensor) -> torch.Tensor:
        self.buf[rank] = x.clone()
        self.bar.wait()
        tot = self.buf[0].clone()
        for i in range(1, self.n):
            tot = tot + self.buf[i]
        out = tot.chunk(self.n, dim=0)[rank].clone()
        self.bar.wait()
        return out

    def all_to_all(self, rank: int, x: torch.Tensor) -> torch.Tensor:
        self.buf[rank] = x.clone()
        self.bar.wait()
        out = torch.cat([self.buf[i].chunk(self.n, dim=0)[rank] for i in range(self.n)], dim=0)
        self.bar.wait()
        return out


def _run_threads(keys, body, groups):
    res, err = {}, []

    def run(k):
        try:
            res[k] = body(k)
        except BaseException as exc:  # noqa: BLE001
            err.append(exc)
            for g in groups:
                g.bar.abort()

    threads = [threading.Thread(target=run, args=(k,)) for k in keys]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if err:
        raise err[0]
    return res


def _set_mismatches(got_cand: torch.Tensor, ref_cand: torch.Tensor) -> int:
    Th = got_cand.shape[0] // 2
    bad = 0
    for r in range(Th):
        if set(got_cand[Th + r].long().tolist()) != set(ref_cand[1, r].long().tolist()):
            bad += 1
    return bad


# ----------------------------------------------------------------------------- 1. K_SA_V27 short context & first512 order
@pytest.mark.parametrize("NL", [2048, 8192])
def test_k_sa_v27_short_context_zero_fallback(NL):
    """Short rows (nvl in {0, 1, 7, 17, 511, 512, 513}) MUST match exact reference with ZERO fallback loops."""
    torch.manual_seed(2701 + NL)
    T, window = 128, 32
    W = T // window
    LB = NL // 8
    NBLK = LB + 8
    pos_vals = [0, 2, 3, 7, 35, 64, 130, 1024, 4088, 4092, 4096, 4100, 4104, 4110, 4120, 4150]
    positions = torch.tensor([pos_vals[i % len(pos_vals)] for i in range(T)], dtype=torch.int32)
    seq_end = torch.full((W,), 100000, dtype=torch.int32)
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) + w * 2) % (NBLK - 1) + 1 for w in range(W)], dim=0)
    q_idx = (torch.randn(T, 4, 128) * 0.5).to(torch.bfloat16)
    comp = (torch.randn(NBLK, 8, 128) * 0.5).to(torch.bfloat16)
    comp[0].zero_()

    stats = []
    kernels = make_v27_cpu_kernels(stats_log=stats)
    lbt_col = V2.build_lbt_col(lbt)

    for shard in (0, 1):
        aux, nch = V2.build_front_v2_aux(positions, seq_end, torch.tensor([shard]), NL, W)
        for h in (0, 1):
            ro = torch.tensor([[h * (T // 2)]], dtype=torch.int32)
            wo = torch.tensor([[(h * (T // 2)) // window]], dtype=torch.int32)
            got = kernels["scores_topk"](q_idx.reshape(T, 512), comp, lbt_col, aux, ro, wo, nch)
            ref = V2.scores_topk_v2_ref(q_idx, comp, lbt, positions, seq_end, shard, h * 2 + shard, window)
            assert _set_mismatches(got, ref) == 0, f"NL={NL} shard={shard} h={h} set mismatch"
            # Also check exact score-to-gid pairing on short rows (catches any first512_ids mismatch!)
            Th = T // 2
            for r in range(Th):
                row_abs = h * Th + r
                if float(aux[row_abs, 0].item()) <= 512.0:
                    got_map = dict(zip(got[Th + r].long().tolist(), got[r].tolist()))
                    ref_map = dict(zip(ref[1, r].long().tolist(), ref[0, r].tolist()))
                    assert set(got_map.keys()) == set(ref_map.keys())
                    for gid, gv in got_map.items():
                        assert abs(gv - ref_map[gid]) < 1e-4, f"short row {row_abs} gid={gid}: {gv} vs {ref_map[gid]}"
            # Verify ZERO fallback loops ran (for NL=2048: only resolve_ties + fallback_single; all 0!)
            lt = stats[-1][1]["loop_trips"]
            if NL <= 2048:
                assert all(t == 0 for t in lt), f"NL=2048 short context ran fallback/tie loop: {lt}"
            else:
                # Per window (2 windows/prog at T=128, W=4 -> 1 window/prog here):
                # score_chunk, fill_tail, p2_1, p2_2, gather_cv, resolve_ties, fix_stream
                assert lt[-1] == 0 and lt[-2] == 0, f"NL=8192 short context ran tie/fallback loop: {lt}"


# ----------------------------------------------------------------------------- 2. K_SA_V27 dynamic power-of-2 topk at 262k
@pytest.mark.parametrize(
    "case_name,max_pos,pad_dummy_pos,want_chunks,want_p2,comp_fp8",
    [
        ("shallow_16k_in_262k", 16383, None, 1, 1, False),
        ("mid_40k_in_262k_fp8", 40960, None, 2, 2, True),
        ("mean_82k_in_262k_fp8", 81920, None, 3, 4, True),
        ("full_262k_bf16", 262143, None, 8, 8, False),
        ("pad_tail_no_inflate", 16383, 262143, 1, 1, True),
    ],
)
def test_k_sa_v27_dynamic_power_of_2_chunks_262k(case_name, max_pos, pad_dummy_pos, want_chunks, want_p2, comp_fp8):
    """At NL = 32,768 (C = 262k), K_SA_V27 runs ONLY `want_chunks` score chunks, `want_p2 - want_chunks` tail fills,
    and dispatches ONLY the single exact power-of-2 `nisa.topk(n = want_p2 * 4096)` (both BF16 & FP8 `comp`)!"""
    torch.manual_seed(2777 + want_chunks + int(comp_fp8))
    NL = 32768
    LB = NL // 8
    T, window = 128, 32
    W = T // window
    # Use unique physical blocks up to 40k (NBLK=1024 -> 0 aliased blocks -> proves tie-free skip lt[7]==0 even at p2=2!);
    # for 82k / 262k keep compact NBLK=256 (aliased blocks create genuine exact score ties -> lt[7] in {0, 1}, lt[8]==0!)
    unique_blks = (want_chunks <= 2)
    NBLK = 1024 if unique_blks else 256
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) * 7 + w * 13) % (NBLK - 1) + 1 for w in range(W)], dim=0)
    starts = [max(0, max_pos - window + 1 - w * 256) for w in range(W)]
    positions = torch.cat([torch.arange(st, st + window, dtype=torch.int32) for st in starts], dim=0)
    seq_end = torch.tensor([st + window for st in starts], dtype=torch.int32)
    if pad_dummy_pos is not None:
        positions[(W - 1) * window:] = pad_dummy_pos
        seq_end[W - 1] = starts[W - 1]

    q_idx = (torch.randn(T, 4, 128) * 0.5).to(torch.bfloat16)
    comp_dt = torch.float8_e4m3fn if comp_fp8 else torch.bfloat16
    comp = Q.to_pool_dtype((torch.randn(NBLK, 8, 128) * 0.5).to(torch.bfloat16), comp_dt)
    comp[0].zero_()

    stats = []
    kernels = make_v27_cpu_kernels(stats_log=stats)
    lbt_col = V2.build_lbt_col(lbt)
    aux, nch = V2.build_front_v2_aux(positions, seq_end, torch.tensor([1]), NL, W)
    assert int(nch.item()) == want_chunks, f"{case_name}: n_chunks={int(nch.item())} != {want_chunks}"

    ro = torch.tensor([[0]], dtype=torch.int32)
    wo = torch.tensor([[0]], dtype=torch.int32)
    got = kernels["scores_topk"](q_idx.reshape(T, 512), comp, lbt_col, aux, ro, wo, nch)
    ref = V2.scores_topk_v2_ref(q_idx, comp, lbt, positions, seq_end, 1, 1, window)
    assert _set_mismatches(got, ref) == 0, f"{case_name}: set mismatch!"

    # Loop order for MAX_CH = 8 (1 window/prog):
    # [0]=score_chunk, [1]=fill_tail_keys, [2..5]=p2_topk(1,2,4,8), [6]=gather_cv, [7]=resolve_ties, [8]=fix_stream
    lt = stats[-1][1]["loop_trips"]
    assert lt[0] == want_chunks, f"{case_name}: score_chunk={lt[0]} != {want_chunks}"
    assert lt[1] == want_p2 - want_chunks, f"{case_name}: fill_tail={lt[1]} != {want_p2 - want_chunks}"
    p2_flags = lt[2:6]
    want_flags = [int(k == want_p2) for k in (1, 2, 4, 8)]
    assert p2_flags == want_flags, f"{case_name}: p2_topk flags={p2_flags} != {want_flags}"
    assert lt[6] == want_chunks, f"{case_name}: gather_cv={lt[6]} != {want_chunks}"
    assert lt[8] == 0, f"{case_name}: unexpected full fallback trips={lt}"
    if unique_blks:
        assert lt[7] == 0, f"{case_name}: expected tie-free skip (lt[7]==0) on unique physical blocks, got {lt}"


# ----------------------------------------------------------------------------- 3. K_SA_V27 tie-skip + exact ties + fallback
@pytest.mark.parametrize("NL", [2048, 8192])
def test_k_sa_v27_ties_skip_and_fallback(NL):
    """Test (a) tie-free skip (0 tie-break trips), (b) exact rank-512 tie inside candidates (1 tie-break trip, 0 full
    fallback!), and (c) >512-way bf16-high-bit tie triggering exact synced fallback alongside a short (<512) row."""
    torch.manual_seed(2730 + NL)
    T, window = 128, 32
    W = T // window
    LB = NL // 8
    NBLK = LB + 8
    pos_base = 8000 if NL <= 2048 else 16000
    positions = torch.cat([torch.arange(pos_base, pos_base + window, dtype=torch.int32) for _ in range(W)], dim=0)
    positions[0] = 80  # short row (nvl = 10 on shard 0)
    seq_end = torch.full((W,), 100000, dtype=torch.int32)
    lbt = torch.stack([torch.arange(1, LB + 1, dtype=torch.int32) for _ in range(W)], dim=0)
    q_idx = (torch.randn(T, 4, 128) * 0.5).to(torch.bfloat16)
    comp = (torch.randn(NBLK, 8, 128) * 0.5).to(torch.bfloat16)
    comp[0].zero_()

    lbt_col = V2.build_lbt_col(lbt)
    aux, nch = V2.build_front_v2_aux(positions, seq_end, torch.tensor([0]), NL, W)
    ro = torch.zeros((1, 1), dtype=torch.int32)
    wo = torch.zeros((1, 1), dtype=torch.int32)

    # (a) Tie-free tile -> resolve_ties == 0 AND fallback == 0
    stats_a = []
    got_a = make_v27_cpu_kernels(stats_log=stats_a)["scores_topk"](q_idx.reshape(T, 512), comp, lbt_col, aux, ro, wo, nch)
    ref_a = V2.scores_topk_v2_ref(q_idx, comp, lbt, positions, seq_end, 0, 0, window)
    assert _set_mismatches(got_a, ref_a) == 0
    assert stats_a[-1][1]["loop_trips"][-2:] == [0, 0], f"Expected 0 tie & 0 fb trips: {stats_a[-1][1]['loop_trips']}"

    # (b) Exact in-candidate rank-512 tie: strictly positive q_idx_t so every deep row scores 500 groups at ~81.4,
    #     44 groups tied at exact FP32 ~40.7 across rank 512, and remaining groups at 0.0 -> H > kmin (fb == 0) AND
    #     cge == 544 > 512 (resolve_ties == 1)!
    comp_t = torch.zeros_like(comp)
    q_idx_t = (torch.rand(T, 4, 128) * 0.2 + 0.8).to(torch.bfloat16)
    comp_t[1:63].fill_(2.0)
    comp_t[63, :4].fill_(2.0)
    comp_t[63, 4:].fill_(1.0)
    comp_t[64:69].fill_(1.0)  # +44 groups tied at exact score 1.0 -> need lowest 12 of 44!
    stats_b = []
    got_b = make_v27_cpu_kernels(stats_log=stats_b)["scores_topk"](
        q_idx_t.reshape(T, 512), comp_t, lbt_col, aux, ro, wo, nch
    )
    ref_b = V2.scores_topk_v2_ref(q_idx_t, comp_t, lbt, positions, seq_end, 0, 0, window)
    assert _set_mismatches(got_b, ref_b) == 0, f"In-candidate tie mismatch at NL={NL}!"
    lt_b = stats_b[-1][1]["loop_trips"]
    assert lt_b[-2] == 1 and lt_b[-1] == 0, f"Expected [resolve_ties=1, fb=0] at NL={NL}, got {lt_b}"

    # (c) >512-way identical bf16-high-bit tie on row 1 -> synced exact fallback triggers!
    comp_fb = comp.clone()
    comp_fb[1:].fill_(1.0)
    q_idx_fb = q_idx.clone()
    q_idx_fb[1].fill_(1.0)
    stats_c = []
    got_c = make_v27_cpu_kernels(stats_log=stats_c)["scores_topk"](
        q_idx_fb.reshape(T, 512), comp_fb, lbt_col, aux, ro, wo, nch
    )
    ref_c = V2.scores_topk_v2_ref(q_idx_fb, comp_fb, lbt, positions, seq_end, 0, 0, window)
    assert _set_mismatches(got_c, ref_c) == 0, f"Fallback mismatch at NL={NL}!"
    lt_c = stats_c[-1][1]["loop_trips"]
    assert any(t >= 1 for t in lt_c[-1:] if NL > 2048) or (NL <= 2048 and lt_c[-1] == 1), (
        f"Expected fallback trip on >512-way tie, got {lt_c}"
    )


# ----------------------------------------------------------------------------- 4. C=16k sel_to_gb + masked_chunk
@pytest.mark.parametrize("kv_fp8", [False, True])
def test_qsa_pf_sel_to_gb_s2_and_masked_chunk_16k(kv_fp8):
    """Verify `qsa_pf_sel_to_gb_s2` (bitwise) and `qsa_pf_masked_chunk_s2` (BF16 & FP8 KV) at C = 16384."""
    torch.manual_seed(2740 + int(kv_fp8))
    T, window, W, NL = 256, 128, 2, 2048
    LB = NL // 8
    NBLK = LB + 16
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) + w * 9) % (NBLK - 1) + 1 for w in range(W)], dim=0)
    kv_dt = torch.float8_e4m3fn if kv_fp8 else torch.bfloat16
    k_pool = Q.to_pool_dtype((torch.randn(NBLK, 32, 1, 256) * 0.35).to(torch.bfloat16), kv_dt)
    v_pool = Q.to_pool_dtype((torch.randn(NBLK, 32, 1, 256) * 0.35).to(torch.bfloat16), kv_dt)
    k_pool[0].zero_()
    v_pool[0].zero_()

    # Window 0: deep near 16k; Window 1: shallow + half-padded tail!
    positions = torch.cat([torch.arange(15000, 15000 + window, dtype=torch.int32),
                           torch.arange(120, 120 + window, dtype=torch.int32)], dim=0)
    seq_end = torch.tensor([15000 + window, 120 + window // 2], dtype=torch.int32)
    sel_gid = torch.full((T, 512), V27.INVALID_GID, dtype=torch.int32)
    for r in range(T):
        p = int(positions[r].item())
        ng = (p + 1) // 4
        kv = min(512, ng)
        if kv > 0:
            base = max(0, ng - kv)
            sel_gid[r, :kv] = torch.arange(base, base + kv, dtype=torch.int32)
    # Put garbage in pad rows' sel_gid to verify pad rows stay strictly BIG!
    sel_gid[window + window // 2:, :32] = torch.arange(32, dtype=torch.int32)

    q12 = (torch.randn(T, 12, 256) * 0.8).to(torch.bfloat16)
    kernels = make_v27_cpu_kernels()

    for shard in (0, 1):
        sh_t = torch.tensor([[shard]], dtype=torch.int32)
        gb_g = kernels["sel_to_gb"](sel_gid, lbt, positions.view(T, 1), seq_end.view(W, 1), sh_t)
        gb_r = V27.sel_to_gb_v27_ref(sel_gid, lbt, positions.view(T, 1), seq_end.view(W, 1), shard)
        assert torch.equal(gb_g, gb_r), f"sel_to_gb mismatch shard={shard}"

        ks = Q.KV_K_SCALE if kv_fp8 else 1.0
        q12_s = (q12 * (ks / (256 ** 0.5))).to(torch.bfloat16)
        prel = (positions.to(torch.int32) - shard * 32).to(torch.float32).view(T, 1)
        ntw = V27.build_v27_ntile_w(positions, seq_end, sh_t, W, LB, KB=2048)
        om, mm, lm = kernels["masked_chunk"](q12_s, k_pool, v_pool, lbt, gb_g, prel, ntw)
        or_, mr_, lr_ = V27.union_attn_v27_ref(q12, k_pool, v_pool, lbt, positions, seq_end, sel_gid, shard, W,
                                               k_scale=ks)
        pad_m = positions >= seq_end.repeat_interleave(window)
        assert (lm[pad_m] == 0.0).all() and (om[pad_m] == 0.0).all() and (mm[pad_m] <= -1e28).all()
        vis = (~pad_m)[:, None] & (lr_ > 0)
        m_err = (mm[vis] - mr_[vis]).abs().max().item()
        o_got = om / lm.clamp_min(1e-30)[..., None]
        o_ref = or_ / lr_.clamp_min(1e-30)[..., None]
        o_err = ((o_got - o_ref)[vis].norm(dim=-1) / o_ref[vis].norm(dim=-1).clamp_min(1e-6)).max().item()
        assert m_err < 5e-3 and o_err < 1.5e-2, f"masked_chunk shard={shard} fp8={kv_fp8}: m={m_err} o={o_err}"


# ----------------------------------------------------------------------------- 5. TR=32 K_PREP_PLAN_V27 + K_ATTN_V27
@pytest.mark.parametrize(
    "NL,kv_fp8,shallow_262k",
    [
        (2048, False, False),
        (8192, False, False),
        (8192, True, False),
        (16384, False, False),
        (32768, False, True),   # 262k:82k -> dynamic n_halves == 1!
        (32768, False, False),  # 262k:262k -> dynamic n_halves == 2!
    ],
)
def test_back_v27_prep_plan_and_union_attn_vs_ref(NL, kv_fp8, shallow_262k):
    """Single-pass TR=32 K_PREP_PLAN_V27 + K_ATTN_V27 up to C=262k: dynamic n_halves=1 vs 2, FP8 KV, pad-row
    bitwise invariance, and all-pad 0-trip tile pair!"""
    torch.manual_seed(2750 + NL + int(kv_fp8) + int(shallow_262k) * 100)
    T, window = 128, 32
    W = T // window
    LB = NL // 8
    C = LB * 64
    NBLK = min(LB + 8, 256)
    if shallow_262k:
        starts = [0, 4096, 40000, 81920 - window]
    else:
        starts = [0, min(4000, C - window), max(0, C - window), min(12000, C - window)]
    positions = torch.cat([torch.arange(st, st + window, dtype=torch.int32) for st in starts], dim=0)
    # Window 3 is ALL-PAD (seq_end == start -> tile 3 has 0 active rows and 0 trips!)
    seq_end = torch.tensor([starts[0] + window, starts[1] + 20, starts[2] + window, starts[3]], dtype=torch.int32)
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) * 5 + w * 11) % (NBLK - 1) + 1 for w in range(W)], dim=0)

    sel_gid = torch.full((T, 512), V27.INVALID_GID, dtype=torch.int32)
    for w in range(W):
        for i in range(window):
            r = w * window + i
            p = int(positions[r].item())
            ng = (p + 1) // 4
            if ng == 0:
                continue
            kv = min(512, ng)
            base = max(0, ng - kv)
            sel_gid[r, :kv] = torch.arange(base, base + kv, dtype=torch.int32)

    kv_dt = torch.float8_e4m3fn if kv_fp8 else torch.bfloat16
    k_pool = Q.to_pool_dtype((torch.randn(NBLK, 32, 1, 256) * 0.25).to(torch.bfloat16), kv_dt)
    v_pool = Q.to_pool_dtype((torch.randn(NBLK, 32, 1, 256) * 0.25).to(torch.bfloat16), kv_dt)
    k_pool[0].zero_()
    v_pool[0].zero_()
    q12 = (torch.randn(T, 12, 256) * 0.6).to(torch.bfloat16)

    nh_t = V27.build_v27_n_halves(positions, seq_end, NL, W)
    want_nh = 2 if (NL == 32768 and not shallow_262k) else 1
    assert int(nh_t.item()) == want_nh, f"NL={NL} shallow={shallow_262k}: n_halves={int(nh_t.item())} != {want_nh}"

    ks = Q.KV_K_SCALE if kv_fp8 else 1.0
    q12_s = (q12 * (ks / (256 ** 0.5))).to(torch.bfloat16)

    for shard in (0, 1):
        kernels = make_v27_cpu_kernels()
        sh_t = torch.tensor([[shard]], dtype=torch.int32)
        G_tr, V_tr, ntr, ntp = kernels["prep_plan"](sel_gid, lbt, positions.view(T, 1), seq_end.view(W, 1), sh_t, nh_t)
        assert int(ntr[3, 0].item()) == 0, "All-pad window 3 must emit 0 trips!"
        V27.verify_prep_plan_v27(G_tr, V_tr, ntr, ntp, sel_gid, lbt, positions, seq_end, shard)

        ou, mu, lu = kernels["union_attn"](q12_s, k_pool, v_pool, G_tr, V_tr, ntr, ntp)
        or_, mr_, lr_ = V27.union_attn_v27_ref(q12, k_pool, v_pool, lbt, positions, seq_end, sel_gid, shard, W,
                                               k_scale=ks)
        pad_m = positions >= seq_end.repeat_interleave(window)
        assert (lu[pad_m] == 0.0).all() and (ou[pad_m] == 0.0).all() and (mu[pad_m] <= -1e28).all()
        vis = (~pad_m)[:, None] & (lr_ > 0)
        m_err = (mu[vis] - mr_[vis]).abs().max().item()
        l_rel = ((lu[vis] - lr_[vis]).abs() / lr_[vis].clamp_min(1e-6)).max().item()
        o_got = ou / lu.clamp_min(1e-30)[..., None]
        o_ref = or_ / lr_.clamp_min(1e-30)[..., None]
        o_err = ((o_got - o_ref)[vis].norm(dim=-1) / o_ref[vis].norm(dim=-1).clamp_min(1e-6)).max().item()
        assert m_err < 5e-3 and l_rel < 1e-2 and o_err < 1.5e-2, (
            f"NL={NL} shard={shard} fp8={kv_fp8}: m={m_err} l={l_rel} o={o_err}"
        )

        # Bitwise invariance of real rows to arbitrary garbage in padded rows' sel_gid!
        if NL == 8192 and not kv_fp8 and shard == 1:
            sel_dirty = sel_gid.clone()
            sel_dirty[pad_m] = torch.arange(512, dtype=torch.int32) * 3 + 7
            G2, V2_, nr2, np2 = kernels["prep_plan"](sel_dirty, lbt, positions.view(T, 1), seq_end.view(W, 1), sh_t, nh_t)
            o2, m2, l2 = kernels["union_attn"](q12_s, k_pool, v_pool, G2, V2_, nr2, np2)
            assert torch.equal(ou[~pad_m], o2[~pad_m])
            assert torch.equal(mu[~pad_m], m2[~pad_m])
            assert torch.equal(lu[~pad_m], l2[~pad_m])


# ----------------------------------------------------------------------------- 6. K_PREP_PLAN_V27 overflow + 100% density
def test_k_prep_plan_v27_extreme_overflow_and_full_density():
    """Adversarial tests: (a) u = 5120 > K_CAP_HALF=4096 at NL=8192 triggers `fallback_extract` with 0 token error,
    (b) 100% density u = 2048 at NL=2048 verifies disjoint sink slot MAX_TRIPS=9, and (c) all-pad pair (n_trips_pair=0)."""
    torch.manual_seed(2760)
    # (a) Extreme overflow at NL = 8192: 10 rows pick disjoint sets of 512 shard-0 groups -> 5120 unique!
    T, W, window, NL = 64, 2, 32, 8192
    LB = NL // 8
    NBLK = 256
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) + w * 11) % (NBLK - 1) + 1 for w in range(W)], dim=0)
    positions = torch.full((T,), 65500, dtype=torch.int32)
    seq_end = torch.tensor([65536, 65500], dtype=torch.int32)  # tile 1 is ALL-PAD!
    lg_all = torch.arange(NL, dtype=torch.int32)
    gid_s0 = ((lg_all >> 3) << 4) | (lg_all & 7)
    sel_gid = torch.full((T, 512), V27.INVALID_GID, dtype=torch.int32)
    for r in range(10):
        sel_gid[r] = gid_s0[r * 512:(r + 1) * 512]
    for r in range(10, 32):
        sel_gid[r] = gid_s0[:512]

    k_pool = (torch.randn(NBLK, 32, 1, 256) * 0.25).to(torch.bfloat16)
    v_pool = (torch.randn(NBLK, 32, 1, 256) * 0.25).to(torch.bfloat16)
    k_pool[0].zero_()
    v_pool[0].zero_()
    q12 = (torch.randn(T, 12, 256) * 0.5).to(torch.bfloat16)
    q12_s = (q12 * (1.0 / 16.0)).to(torch.bfloat16)

    stats = []
    kernels = make_v27_cpu_kernels(stats_log=stats)
    sh0 = torch.tensor([[0]], dtype=torch.int32)
    nh1 = torch.tensor([[1]], dtype=torch.int32)
    G_tr, V_tr, ntr, ntp = kernels["prep_plan"](sel_gid, lbt, positions.view(T, 1), seq_end.view(W, 1), sh0, nh1)
    assert int(ntr[0, 0].item()) >= 20 and int(ntr[1, 0].item()) == 0
    V27.verify_prep_plan_v27(G_tr, V_tr, ntr, ntp, sel_gid, lbt, positions, seq_end, 0)
    # Check fallback_extract ran (gp_body=1, zero_g0=1, run_half=1, qt_build=1, row_body=16x2, fast_reg=0, ov_reg=1, fb_sq=2!)
    lt_pp = stats[-1][1]["loop_trips"]
    assert lt_pp[:7] == [1, 1, 1, 1, 16, 16, 0] and lt_pp[7] == 1 and lt_pp[8] == 2, (
        f"Expected fallback_extract [1,1,1,1,16,16,fast=0,ov=1,nsq=2,...], got {lt_pp}"
    )

    ou, mu, lu = kernels["union_attn"](q12_s, k_pool, v_pool, G_tr, V_tr, ntr, ntp)
    or_, mr_, lr_ = V27.union_attn_v27_ref(q12, k_pool, v_pool, lbt, positions, seq_end, sel_gid, 0, W)
    m_err = (mu[:32] - mr_[:32]).abs().max().item()
    o_err = ((ou[:32] / lu[:32].clamp_min(1e-30)[..., None] - or_[:32] / lr_[:32].clamp_min(1e-30)[..., None]).norm(dim=-1)
             / (or_[:32] / lr_[:32].clamp_min(1e-30)[..., None]).norm(dim=-1).clamp_min(1e-6)).max().item()
    assert m_err < 5e-3 and o_err < 1.5e-2, f"overflow union_attn err: m={m_err} o={o_err}"
    assert (lu[32:] == 0.0).all() and (ou[32:] == 0.0).all()

    # (b) 100% density NL=2048 (all 2048 local groups active in tile 0 -> 8 full trips, tile 1 all-pad -> 0 trips!)
    NL_s = 2048
    LB_s = NL_s // 8
    lbt_s = torch.arange(1, LB_s + 1, dtype=torch.int32).unsqueeze(0).expand(W, LB_s).contiguous()
    lg_s = torch.arange(NL_s, dtype=torch.int32)
    gid_s = ((lg_s >> 3) << 4) | (lg_s & 7)
    sel_s = torch.full((T, 512), V27.INVALID_GID, dtype=torch.int32)
    for r in range(4):
        sel_s[r] = gid_s[r * 512:(r + 1) * 512]
    pos_s = torch.full((T,), 16380, dtype=torch.int32)
    se_s = torch.tensor([16384, 16380], dtype=torch.int32)
    Gs, Vs, ntrs, ntps = kernels["prep_plan"](sel_s, lbt_s, pos_s.view(T, 1), se_s.view(W, 1), sh0, nh1)
    assert int(ntrs[0, 0].item()) == 8 and int(ntrs[1, 0].item()) == 0
    V27.verify_prep_plan_v27(Gs, Vs, ntrs, ntps, sel_s, lbt_s, pos_s, se_s, 0)

    # (c) All-pad pair (n_trips_pair == 0)
    se_z = torch.tensor([0, 0], dtype=torch.int32)
    Gz, Vz, ntrz, ntpz = kernels["prep_plan"](sel_s, lbt_s, pos_s.view(T, 1), se_z.view(W, 1), sh0, nh1)
    assert int(ntpz[0, 0].item()) == 0
    oz, mz, lz = kernels["union_attn"](q12_s, k_pool, v_pool, Gz, Vz, ntrz, ntpz)
    assert (lz == 0.0).all() and (oz == 0.0).all() and (mz <= -1e28).all()


# ----------------------------------------------------------------------------- 7. Fused Prefill Merge+Gate (a2a & ag1)
def test_qsa_pf_pack_olm_and_merge_gate_a2a_ag1():
    """Verify `qsa_pf_pack_olm_s2` + `qsa_pf_merge_gate_{a2a,ag1}[_scaled]_s2` vs fp32 oracle (incl. bitwise a2a==ag1
    and empty rows with m=NEG, l=0, o=0)."""
    torch.manual_seed(2770)
    T, H, D = 256, 12, 256
    o0 = torch.randn(T, H, D, dtype=torch.float32) * 0.5
    m0 = torch.randn(T, H, dtype=torch.float32) * 3.0
    l0 = torch.rand(T, H, dtype=torch.float32) * 6.0 + 0.05
    o1 = torch.randn(T, H, D, dtype=torch.float32) * 0.5
    m1 = torch.randn(T, H, dtype=torch.float32) * 3.0
    l1 = torch.rand(T, H, dtype=torch.float32) * 6.0 + 0.05
    # Empty rows (pad rows): both shards empty, and one-shard-only empty!
    o0[:4].zero_(); m0[:4].fill_(V27.NEG); l0[:4].zero_()
    o1[:2].zero_(); m1[:2].fill_(V27.NEG); l1[:2].zero_()
    gate = torch.randn(T, H // 2, D, dtype=torch.bfloat16) * 1.5

    kernels = make_v27_cpu_kernels()
    olm0 = kernels["pack_olm"](o0, m0, l0)
    olm1 = kernels["pack_olm"](o1, m1, l1)
    assert olm0.shape == (2, T, 6, V27.E_PACK)

    vs_val = Q.KV_V_SCALE
    vs_t = torch.tensor([[vs_val]], dtype=torch.float32)

    for shard in (0, 1):
        sh_t = torch.tensor([[shard]], dtype=torch.int32)
        olm_a2a = torch.stack([olm0[shard], olm1[shard]], dim=0).contiguous()
        olm_ag1 = torch.cat([olm0, olm1], dim=0).contiguous()

        y_a2a = kernels["merge_gate_a2a"](olm_a2a, gate)
        y_ag1 = kernels["merge_gate_ag1"](olm_ag1, gate, sh_t)
        y_ref = V27.merge_gate_v27_ref(o0, m0, l0, o1, m1, l1, gate, shard, v_scale=1.0)

        y_a2a_s = kernels["merge_gate_a2a_scaled"](olm_a2a, gate, vs_t)
        y_ag1_s = kernels["merge_gate_ag1_scaled"](olm_ag1, gate, sh_t, vs_t)
        y_ref_s = V27.merge_gate_v27_ref(o0, m0, l0, o1, m1, l1, gate, shard, v_scale=vs_val)

        assert torch.equal(y_a2a, y_ag1), f"shard={shard}: unscaled a2a != ag1"
        assert torch.equal(y_a2a_s, y_ag1_s), f"shard={shard}: scaled a2a != ag1"
        assert torch.isfinite(y_a2a.float()).all() and (y_a2a[:2] == 0).all()
        assert torch.isfinite(y_a2a_s.float()).all() and (y_a2a_s[:2] == 0).all()

        rel = (y_a2a.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6)
        rel_s = (y_a2a_s.float() - y_ref_s.float()).norm() / y_ref_s.float().norm().clamp_min(1e-6)
        assert rel.item() < 5e-3 and rel_s.item() < 5e-3, f"shard={shard}: rel={rel.item()} rel_s={rel_s.item()}"

    # Zero-copy `qsa_pf_pack_olm_rows_s2` on padded `K_ATTN_V2` layout (W=2, Tw=128 -> NTw_p=13 -> stride 130 + 20 sink!)
    W_p, Tw_p = 2, 128
    _, _, NTw_p, NTP_p = V2.v2_geometry(T, W_p)
    N_pad = (NTP_p + 2) * V2.TR
    o_pad = torch.randn(N_pad, H, D, dtype=torch.float32) * 9.9  # sentinel junk in pad & sink rows!
    m_pad = torch.randn(N_pad, H, dtype=torch.float32) * 9.9
    l_pad = torch.randn(N_pad, H, dtype=torch.float32) * 9.9
    for w_i in range(W_p):
        src0 = w_i * (NTw_p * V2.TR)
        dst0 = w_i * Tw_p
        o_pad[src0:src0 + Tw_p] = o0[dst0:dst0 + Tw_p]
        m_pad[src0:src0 + Tw_p] = m0[dst0:dst0 + Tw_p]
        l_pad[src0:src0 + Tw_p] = l0[dst0:dst0 + Tw_p]
    r_off = V27.build_v27_pack_r_off(T, W_p, "cpu")
    olm0_rows = kernels["pack_olm_rows"](o_pad, m_pad, l_pad, r_off)
    assert torch.equal(olm0_rows, olm0), "qsa_pf_pack_olm_rows_s2 must be bit-identical to qsa_pf_pack_olm_s2!"


# ----------------------------------------------------------------------------- 8. E2E 4-rank TP4 V2.7 vs unsharded qsa_prefill
@pytest.mark.parametrize(
    "case_name,C,T,window,starts,n_valids,merge_impl,fused_idx_gemm,union_impl",
    [
        ("c16k_masked_chunk_a2a", 16384, 256, 128, [0, 8000], [128, 96], "a2a", False, "v2_tr10"),
        ("c64k_hybrid_v2_tr10_a2a_zero_copy", 65536, 256, 128, [0, 32768], [128, 96], "a2a", True, "v2_tr10"),
        ("c64k_hybrid_v2_tr10_ag1_fused_proj", 65536, 256, 64, [100, 12000, 40000, 64000], [64, 64, 64, 32], "ag1", True, "v2_tr10"),
        ("c64k_tr32_union_a2a", 65536, 256, 64, [0, 4096, 32768, 65000], [64, 64, 40, 0], "a2a", False, "tr32"),
    ],
)
def test_e2e_tp4_v27_vs_unsharded_qsa_prefill(case_name, C, T, window, starts, n_valids, merge_impl, fused_idx_gemm, union_impl):
    """End-to-end 4-rank TP4 (kv_shards = 2) `prefill_front_v27 + prefill_back_v27` (Production Hybrid: `C=16k`
    masked_chunk + `C=65k` `v2_tr10` zero-copy `pack_olm_rows` + `a2a`/`ag1` + packed `qkv_idx_proj`, plus `tr32`!)
    vs unsharded `qsa.qsa_prefill`."""
    torch.manual_seed(2780 + C + sum(n_valids) + int(fused_idx_gemm))
    W = T // window
    TP, S_SH = 4, 2
    LB = C // (Q.BLOCK_SIZE * S_SH)

    D_MODEL, HKV_TOT, D_HEAD = 2560, Q.NUM_KV_HEADS, Q.HEAD_DIM
    g = torch.Generator().manual_seed(2780 + C + sum(n_valids))
    lin = lambda o, i, s=1.0: (torch.randn(o, i, generator=g) * (s / i ** 0.5)).to(torch.bfloat16)
    ln = lambda n: (torch.randn(n, generator=g) * 0.1).to(torch.bfloat16)
    w_full = {
        "q_proj": lin(Q.NUM_HEADS * 2 * D_HEAD, D_MODEL),
        "k_proj": lin(HKV_TOT * D_HEAD, D_MODEL),
        "v_proj": lin(HKV_TOT * D_HEAD, D_MODEL),
        "o_proj": lin(D_MODEL, Q.NUM_HEADS * D_HEAD),
        "q_norm": ln(D_HEAD),
        "k_norm": ln(D_HEAD),
        "idx_qk": lin(Q.IDX_HEADS * Q.IDX_DIM + Q.IDX_DIM, D_MODEL, 2.0),
        "idx_q_ln": ln(Q.IDX_DIM),
        "idx_k_ln": ln(Q.IDX_DIM),
    }

    NBLK_FULL = W * (C // Q.BLOCK_SIZE) + 16
    NBLK_SH = W * LB + 16
    full_k = (torch.randn(NBLK_FULL, Q.BLOCK_SIZE, HKV_TOT, D_HEAD) * 0.2).to(torch.bfloat16)
    full_v = (torch.randn(NBLK_FULL, Q.BLOCK_SIZE, HKV_TOT, D_HEAD) * 0.2).to(torch.bfloat16)
    full_comp = (torch.randn(NBLK_FULL, Q.BLOCK_SIZE // Q.RATIO, 128) * 0.2).to(torch.bfloat16)
    full_raw = (torch.randn(NBLK_FULL, Q.BLOCK_SIZE, 128) * 0.2).to(torch.bfloat16)
    for t in (full_k, full_v, full_comp, full_raw):
        t[0].zero_()

    bt_full = torch.zeros((W, C // Q.BLOCK_SIZE), dtype=torch.int32)
    bt_sh = torch.zeros((W, LB), dtype=torch.int32)
    sh_caches = [
        {
            "k": torch.zeros(NBLK_SH, Q.BLOCK_SIZE, 1, D_HEAD, dtype=torch.bfloat16),
            "v": torch.zeros(NBLK_SH, Q.BLOCK_SIZE, 1, D_HEAD, dtype=torch.bfloat16),
            "comp": torch.zeros(NBLK_SH, Q.BLOCK_SIZE // Q.RATIO, 128, dtype=torch.bfloat16),
            "raw": torch.zeros(NBLK_SH, Q.BLOCK_SIZE, 128, dtype=torch.bfloat16),
        }
        for _ in range(TP)
    ]
    for w in range(W):
        nf = C // Q.BLOCK_SIZE
        f_blks = torch.arange(1 + w * nf, 1 + (w + 1) * nf, dtype=torch.int32)
        bt_full[w] = f_blks
        s_blks = torch.arange(1 + w * LB, 1 + (w + 1) * LB, dtype=torch.int32)
        bt_sh[w] = s_blks
        for r in range(TP):
            h, s = r // S_SH, r % S_SH
            src_i, dst_i = f_blks[s::S_SH].long(), s_blks.long()
            sh_caches[r]["k"][dst_i] = full_k[src_i, :, h:h + 1, :]
            sh_caches[r]["v"][dst_i] = full_v[src_i, :, h:h + 1, :]
            sh_caches[r]["comp"][dst_i] = full_comp[src_i]
            sh_caches[r]["raw"][dst_i] = full_raw[src_i]

    x = (torch.randn(T, D_MODEL) * 0.3).to(torch.bfloat16)
    rope_tab = Q.make_rope_table(C + window)
    positions = torch.cat([torch.arange(st, st + window, dtype=torch.int64) for st in starts], dim=0)
    seq_end = torch.tensor([starts[w] + n_valids[w] for w in range(W)], dtype=torch.int64)

    y_ref_list, sel_ref_list = [], []
    full_cache = {"k": full_k, "v": full_v, "comp": full_comp, "raw": full_raw}
    for w in range(W):
        rs = slice(w * window, (w + 1) * window)
        q_w, gate_w, k_w, v_w, grp_w, val_w = Q.qsa_prefill_front(
            x[rs], w_full, full_cache, rope_tab, positions[rs], seq_end[w:w + 1], bt_full[w], select_impl="torch",
        )
        y_w = Q.qsa_prefill_back(
            q_w, gate_w, k_w, v_w, grp_w, val_w, full_cache, positions[rs], bt_full[w], w_full["o_proj"],
            attn_impl="torch_sparse",
        )
        y_ref_list.append(y_w)
        sel_ref_list.append((grp_w[0], val_w[0]))
    y_ref = torch.cat(y_ref_list, dim=0)

    rank_ws = [Q.shard_qsa_weights(w_full, r, TP) for r in range(TP)]
    if fused_idx_gemm:
        rank_ws = [Q.prepare_qsa_weights(rw) for rw in rank_ws]

    kv_groups = [ThreadGroup(S_SH), ThreadGroup(S_SH)]
    tp_group = ThreadGroup(TP)
    kernels = make_v27_cpu_kernels()

    def run_rank(r: int):
        h, s = r // S_SH, r % S_SH
        ag_kv = lambda t: kv_groups[h].all_gather(s, t)
        rs_kv = lambda t: kv_groups[h].reduce_scatter(s, t)
        a2a_kv = lambda t: kv_groups[h].all_to_all(s, t)
        ag_tp = lambda t: tp_group.all_gather(r, t)
        q, gate, sel_gid, valid = V27.prefill_front_v27(
            x, rank_ws[r], sh_caches[r], rope_tab, positions, seq_end, bt_sh,
            torch.tensor([s], dtype=torch.int64), ag=ag_kv, ag_tp=ag_tp,
            tp_rank=torch.tensor([r], dtype=torch.int64), window=window, kernels=kernels,
            fused_idx_gemm=fused_idx_gemm,
        )
        y_part = V27.prefill_back_v27(
            q, gate, sel_gid, valid, sh_caches[r], positions, bt_sh,
            torch.tensor([s], dtype=torch.int64), rank_ws[r]["o_proj"],
            ag=ag_kv, rs=rs_kv, a2a=a2a_kv, window=window, seq_end=seq_end,
            merge_impl=merge_impl, kernels=kernels, union_impl=union_impl,
        )
        return y_part, sel_gid[0]

    outs = _run_threads(range(TP), run_rank, kv_groups + [tp_group])
    y_got = sum(outs[r][0].float() for r in range(TP))
    sel_got = outs[0][1]
    for r in range(1, TP):
        assert torch.equal(outs[r][1], sel_got)

    for w in range(W):
        nv = n_valids[w]
        if nv == 0:
            continue
        rs = slice(w * window, w * window + nv)
        grp_r, val_r = sel_ref_list[w]
        if not fused_idx_gemm:
            for i in range(nv):
                row_idx = w * window + i
                g_vis = val_r[i].reshape(513, 4)[:512].any(dim=-1)
                ref_set = set(grp_r[i, :512][g_vis].tolist())
                got_set = set(g for g in sel_got[row_idx].tolist() if g >= 0)
                assert got_set == ref_set, f"{case_name} w={w} i={i}: got {len(got_set)} vs ref {len(ref_set)}"
        diff = (y_got[rs] - y_ref[rs].float()).norm() / y_ref[rs].float().norm().clamp(min=1e-6)
        assert diff.item() < 2e-2, f"{case_name} w={w}: rel L2 error {diff.item():.4f} >= 0.02"


# ----------------------------------------------------------------------------- 8b. Engine config & program wiring
def test_engine_config_and_program_v27_wiring(monkeypatch):
    """Verify `FLASHNEXT_QSA_PREFILL_V2=27` / `FLASHNEXT_QSA_PREFILL_V27=1` config parsing, `EngineConfig`
    validation (keeping V2.6 `=1` intact!), and `program.build_stages` stage generation for V2.7 Hybrid."""
    import types
    from merlin.serving.qwen3_8_flash_next.neuron.engine import config as eng_cfg
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as eng_prog

    monkeypatch.delenv(eng_cfg.QSA_PREFILL_V2_ENV, raising=False)
    monkeypatch.delenv(eng_cfg.QSA_PREFILL_V27_ENV, raising=False)
    imp_def = eng_cfg.pd_prefill_impls()
    assert imp_def["qsa_front"] == "chunk" and imp_def["qsa_prefill_attn"] == "union_pd"

    monkeypatch.setenv(eng_cfg.QSA_PREFILL_V2_ENV, "1")
    imp_v26 = eng_cfg.pd_prefill_impls()
    assert imp_v26["qsa_front"] == "chunk_v2" and imp_v26["qsa_back"] == "chunk_v2"
    assert imp_v26["qsa_prefill_attn"] == "union_v2"

    monkeypatch.setenv(eng_cfg.QSA_PREFILL_V2_ENV, "27")
    imp_v27 = eng_cfg.pd_prefill_impls()
    assert imp_v27["qsa_front"] == "chunk_v27" and imp_v27["qsa_back"] == "chunk_v27"
    assert imp_v27["qsa_prefill_attn"] == "union_v27"

    monkeypatch.setenv(eng_cfg.QSA_PREFILL_V2_ENV, "0")
    monkeypatch.setenv(eng_cfg.QSA_PREFILL_V27_ENV, "1")
    assert eng_cfg.pd_prefill_impls()["qsa_front"] == "chunk_v27"

    ecfg = eng_cfg.EngineConfig(
        layers=(3,), world=16, tp=4, ep=16, dp_mode="split",
        tp_collective="reduce_scatter_all_gather", kv_shards=2,
        prefill_varlen="window", prefill_window=512, prefill_buckets=(2048,),
        context_buckets=(2048, 16384, 65536, 131072, 262144),
        impls=imp_v27, granularity="layer",
    )
    cfg = types.SimpleNamespace(hidden_size=2560, hc_count=4, rms_norm_eps=1e-6)
    dummy_w = {"layers": {3: {"kind": "qsa"}}}
    for gran in ("layer", "op"):
        ecfg_g = eng_cfg.EngineConfig(**{**ecfg.to_dict(), "granularity": gran})
        st = eng_prog.build_stages(ecfg_g, cfg, dummy_w, "prefill")
        names = [s.name for s in st]
        if gran == "op":
            assert "L3.qsa_proj" in names and "L3.qsa_select" in names and "L3.qsa_back" in names
        else:
            assert "L3.qsa_front" in names and "L3.qsa_back" in names
        back_st = next(s for s in st if s.name == "L3.qsa_back")
        assert "seq_end" in back_st.reads


# ----------------------------------------------------------------------------- 9. Static AST SDK 2.33 invariants
def test_sdk_233_v27_static_source_invariants():
    """Enforce static SDK 2.33 invariants via AST on `qsa_prefill_v27_nki.py`:
    - B07: zero `oob_mode.skip`.
    - B14: zero `nl.power`, zero mixed arithmetic+bitwise `tensor_scalar` / `scalar_tensor_tensor`, zero `.view(` on `dst=`.
    - `nki.jit` safety: zero `lambda` passed to `nl.fori_loop`, zero SBUF allocs inside ANY `fori_loop` body closure!
    - B03: all 10 top-level entry points have distinct `__qualname__` and distinct `nki_cache_key.salted_key`."""
    src_path = Path(__file__).resolve().parents[1] / "ops" / "qsa_prefill_v27_nki.py"
    tree = ast.parse(src_path.read_text())
    bit_ops = {"bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift"}
    fori_body_names = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr == "skip" and isinstance(node.value, ast.Attribute) and node.value.attr == "oob_mode":
                raise AssertionError(f"L{node.lineno}: B07 violation: oob_mode.skip used!")
            if node.attr == "power" and isinstance(node.value, ast.Name) and node.value.id == "nl":
                raise AssertionError(f"L{node.lineno}: B14 violation: nl.power used!")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            kw = {k.arg: ast.unparse(k.value) for k in node.keywords}
            if node.func.attr in ("tensor_scalar", "scalar_tensor_tensor"):
                op0, op1 = kw.get("op0", ""), kw.get("op1", "")
                if op0 and op1:
                    o0_bit = any(b in op0 for b in bit_ops)
                    o1_bit = any(b in op1 for b in bit_ops)
                    assert o0_bit == o1_bit, (
                        f"L{node.lineno}: mixed arith/bitwise {node.func.attr}(op0={op0}, op1={op1})"
                    )
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "nisa" and "dst" in kw:
                assert ".view(" not in kw["dst"], f"L{node.lineno}: .view(...) on dst= `{kw['dst']}`!"
            if node.func.attr == "fori_loop":
                assert len(node.args) == 3, f"L{node.lineno}: unexpected fori_loop args"
                assert not isinstance(node.args[2], ast.Lambda), f"L{node.lineno}: lambda in nl.fori_loop!"
                if isinstance(node.args[2], ast.Name):
                    fori_body_names.add(node.args[2].id)

    # ZERO SBUF or register allocations inside ANY nl.fori_loop body closure OR its called helpers across ALL 11 kernels!
    assert len(fori_body_names) >= 16
    checked_closures = fori_body_names | {
        "_run_topk_p2", "_fb_topk_p2", "load_tile", "proc_tile",
        "build_half_bitmap", "lookup_and_emit_chunk", "stage_and_emit_synced",
        "prefetch_trip", "compute_trip", "qk_hq", "pv_hq", "qk_h", "pv_h",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in checked_closures:
            for call in ast.walk(node):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                    if call.func.attr == "ndarray":
                        kw = {k.arg: ast.unparse(k.value) for k in call.keywords}
                        assert kw.get("buffer") != "nl.sbuf", (
                            f"L{call.lineno}: SBUF alloc inside nl.fori_loop body/helper `{node.name}` (NCC_IGCA040 risk!)"
                        )
                    if call.func.attr == "register_alloc":
                        raise AssertionError(
                            f"L{call.lineno}: register_alloc inside nl.fori_loop body/helper `{node.name}`!"
                        )

    # All 11 top-level entry points have distinct qualnames & distinct source-salted NEFF keys (B03!)
    mod = load_v27_nki_module()
    entries = [
        mod.qsa_prefill_v27_scores_topk,
        mod.qsa_pf_sel_to_gb_s2,
        mod.qsa_pf_masked_chunk_s2,
        mod.qsa_prefill_v27_prep_plan,
        mod.qsa_prefill_v27_union_attn,
        mod.qsa_pf_pack_olm_s2,
        mod.qsa_pf_pack_olm_rows_s2,
        mod.qsa_pf_merge_gate_a2a_s2,
        mod.qsa_pf_merge_gate_a2a_scaled_s2,
        mod.qsa_pf_merge_gate_ag1_s2,
        mod.qsa_pf_merge_gate_ag1_scaled_s2,
    ]
    qnames = [fn.__qualname__ for fn in entries]
    assert len(set(qnames)) == 11, f"B03 duplicate qualnames: {qnames}"
    keys = [nki_cache_key.salted_key(fn.__qualname__, fn) for fn in entries]
    assert len(set(keys)) == 11, f"B03 colliding cache keys: {keys}"


# ----------------------------------------------------------------------------- 10. Real nki.simulate over ALL 10 V2.7 kernels
def test_real_nki_simulate_v27_self_test():
    """Run real `nki.simulate(nki.jit(fn))[2]` over ALL 10 V2.7 NKI kernels (BF16 & FP8 + overflow fallback)."""
    nki = pytest.importorskip("nki")
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v27_nki as K27
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v2_nki as K2

    import ml_dtypes
    import numpy as np

    def _to_np(t):
        if t.dtype == torch.bfloat16:
            return t.detach().cpu().float().numpy().astype(ml_dtypes.bfloat16)
        if t.dtype == torch.float8_e4m3fn:
            return t.detach().cpu().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3)
        return np.ascontiguousarray(t.detach().cpu().numpy())

    def _from_np(o):
        o = np.asarray(o)
        if o.dtype.name == "bfloat16":
            return torch.from_numpy(o.astype(np.float32)).to(torch.bfloat16)
        if o.dtype.name == "float8_e4m3":
            return torch.from_numpy(o.view(np.uint8).copy()).view(torch.float8_e4m3fn)
        return torch.from_numpy(np.ascontiguousarray(o))

    def _sim(fn):
        sim_fn = nki.simulate(nki.jit(fn))

        def call(*args):
            res = sim_fn[2](*[_to_np(a) for a in args])
            if isinstance(res, (tuple, list)):
                return tuple(_from_np(r) for r in res)
            return _from_np(res)
        return call

    sim_kernels = {
        "scores_topk": _sim(K27.qsa_prefill_v27_scores_topk),
        "v2_scores_topk": _sim(K2.qsa_prefill_v2_scores_topk),
        "count_emit": _sim(K2.qsa_prefill_v2_count_emit),
        "v2_union_prep": _sim(K2.qsa_prefill_v2_union_prep),
        "v2_union_plan": _sim(K2.qsa_prefill_v2_union_plan),
        "v2_union_attn": _sim(K2.qsa_prefill_v2_union_attn),
        "sel_to_gb": _sim(K27.qsa_pf_sel_to_gb_s2),
        "masked_chunk": _sim(K27.qsa_pf_masked_chunk_s2),
        "prep_plan": _sim(K27.qsa_prefill_v27_prep_plan),
        "union_attn": _sim(K27.qsa_prefill_v27_union_attn),
        "pack_olm": _sim(K27.qsa_pf_pack_olm_s2),
        "pack_olm_rows": _sim(K27.qsa_pf_pack_olm_rows_s2),
        "merge_gate_a2a": _sim(K27.qsa_pf_merge_gate_a2a_s2),
        "merge_gate_a2a_scaled": _sim(K27.qsa_pf_merge_gate_a2a_scaled_s2),
        "merge_gate_ag1": _sim(K27.qsa_pf_merge_gate_ag1_s2),
        "merge_gate_ag1_scaled": _sim(K27.qsa_pf_merge_gate_ag1_scaled_s2),
    }
    # 1. C = 16k (NL=2048, T=256, window=128): exercises sel_to_gb rev 2 + masked_chunk + merge_gate!
    V27.prefill_v27_self_test("cpu", NL=2048, T=256, window=128, shard=1, kernels=sim_kernels, strict=True, mode="hybrid")
    # 2. C = 65k (NL=8192, T=256, window=128): hybrid V2.6 TR=10 + zero-copy pack_olm_rows + K_SA_V27 (BF16 & FP8)!
    V27.prefill_v27_self_test("cpu", NL=8192, T=256, window=128, shard=0, kernels=sim_kernels, strict=True, mode="hybrid")
    V27.prefill_v27_self_test("cpu", NL=8192, T=256, window=128, shard=1, kernels=sim_kernels, strict=True,
                              kv_dtype=torch.float8_e4m3fn, comp_dtype=torch.float8_e4m3fn, mode="hybrid")
    # 3. Explicit K_PREP_PLAN_V27 overflow (u = 5120 > 4096) in real nki.simulate!
    T_ov, W_ov, NL_ov = 256, 4, 8192
    LB_ov = NL_ov // 8
    sel_ov = torch.full((T_ov, 512), V27.INVALID_GID, dtype=torch.int32)
    for r in range(10):
        lg = torch.arange(r * 512, (r + 1) * 512, dtype=torch.int32)
        sel_ov[r] = lg + (lg & ~7)
    lbt_ov = torch.arange(1, LB_ov + 1, dtype=torch.int32).unsqueeze(0).expand(W_ov, LB_ov).contiguous()
    pos_ov = torch.full((T_ov, 1), 65500, dtype=torch.int32)
    se_ov = torch.full((W_ov, 1), 65536, dtype=torch.int32)
    sh_ov = torch.tensor([[0]], dtype=torch.int32)
    nh_ov = torch.tensor([[1]], dtype=torch.int32)
    G_ov, V_ov, nr_ov, np_ov = sim_kernels["prep_plan"](sel_ov, lbt_ov, pos_ov, se_ov, sh_ov, nh_ov)
    assert int(nr_ov[0, 0].item()) >= 20
    V27.verify_prep_plan_v27(G_ov, V_ov, nr_ov, np_ov, sel_ov, lbt_ov, pos_ov, se_ov, 0)
