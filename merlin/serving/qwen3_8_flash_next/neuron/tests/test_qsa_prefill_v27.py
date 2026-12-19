"""Comprehensive CPU & real `nki.simulate` verification suite for Clean-Slate V2.7 QSA Prefill (`qsa_prefill_v27*.py`).

Executes the served V2.7 NKI kernels (plus `K_B2_EMIT_V2` and the V2.6 union kernels) across LNC2 programs
(`pid = 0, 1`) via `_nki_cpu_verifier` and real `nki.simulate` (when `nki` is installed), enforcing Neuron SDK 2.33
invariants (B01, B02, B03, B07, B08, B14, zero loop-internal SBUF allocs, pure-BF16 weight contract) and verifying
exact numerical parity against pure-PyTorch oracles, `qsa_union_pd.sparse_partials_ref`, and unsharded
`qsa.qsa_prefill`:
  1. `K_SA_V27`: short-context zero-fallback fast path (`first512_ids` exact `8*p + j` order), dynamic power-of-2
     `n_topk in {4096, 8192, 16384, 32768}` at `262k` (both BF16 & FP8 `comp`), tie-free radix-4 skip (0 trips),
     in-candidate exact ties (1 trip, 0 fallback), and >512-way bf16-tie synced fallback.
  2. `C = 16384` fast back: `qsa_pf_sel_to_gb_s2` bitwise vs oracle + `qsa_pf_masked_chunk_s2` (BF16 & FP8 KV pools).
  3. Fused LNC2 prefill merge+gate: `qsa_pf_pack_olm[_rows]_s2` + `qsa_pf_merge_gate_a2a[_scaled]_s2` vs fp32 oracle
     (incl. empty-row zero safety).
  4. End-to-end 4-rank TP4 (`kv_shards = 2`) `prefill_front_v27 + prefill_back_v27` (`C=16k` masked_chunk + `C=65k`
     V2.6 `TR=10` union with the stq K_ATTN_V2, zero-copy `pack_olm_rows`, `a2a`, packed `qkv_idx_proj`) vs unsharded
     `qsa.qsa_prefill`, and at the served `T = 4096, W = 8` geometry.
  5. Static AST SDK 2.33 invariants + real `nki.simulate` of the served V2.7 kernels (the start-up self-test).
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
    load_v2_nki_module,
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


def test_k_sa_v27_per_window_pair_n_chunks_mixed_262k():
    """Verify Q3a per-window-pair `n_chunks`/`p2_ch` with adjacent LNC2 pairing (`w_delta = wl * nprog + pid`) and
    Q3b multi-tile (`nbt_w = 2, RB = 128`) hoisted `tie_s` / `lo_all` / `ch_f_all` + `max_b` reduction."""
    torch.manual_seed(2779)
    NL = 32768
    LB = NL // 8
    T, Tw, W, NBLK = 256, 32, 8, 256  # Th=128, rows_p=64, nw=2 -> h=0: (w0,w1),(w2,w3); h=1: (w4,w5),(w6,w7)
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) * 7 + w * 13) % (NBLK - 1) + 1 for w in range(W)], dim=0)
    starts = [16000, 16300, 134000, 16000, 16000, 134000, 16000, 16000]
    n_valids = [Tw, Tw, Tw, 0, 0, Tw, 0, 0]
    positions = torch.cat([torch.arange(st, st + Tw, dtype=torch.int32) for st in starts], dim=0)
    seq_end = torch.tensor([starts[w] + n_valids[w] for w in range(W)], dtype=torch.int32)
    q_idx = (torch.randn(T, 4, 128) * 0.5).to(torch.bfloat16)
    comp = Q.to_pool_dtype((torch.randn(NBLK, 8, 128) * 0.5).to(torch.bfloat16), torch.float8_e4m3fn)
    comp[0].zero_()
    lbt_col = V2.build_lbt_col(lbt)

    # h=0 (shard=1): wl=0 (w0,w1) -> 16k nch=1,p2=1; wl=1 (w2=134k,w3=pad) -> nch=5,p2=8.
    # h=1 (shard=0): wl=0 (w4=pad,w5=134k) -> nch=5,p2=8 (pid=1 drives pid=0); wl=1 (w6,w7=pad) -> nch=1,p2=1.
    for h, shard, want in ((0, 1, ((1, 0, 1), (5, 3, 8))), (1, 0, ((5, 3, 8), (1, 0, 1)))):
        aux, nch = V2.build_front_v2_aux(positions, seq_end, torch.tensor([shard]), NL, W)
        assert int(nch.item()) == 5
        stats = []
        ro = torch.tensor([[h * (T // 2)]], dtype=torch.int32)
        wo = torch.tensor([[h * (W // 2)]], dtype=torch.int32)
        got = make_v27_cpu_kernels(stats_log=stats)["scores_topk"](q_idx.reshape(T, 512), comp, lbt_col, aux, ro, wo, nch)
        ref = V2.scores_topk_v2_ref(q_idx, comp, lbt, positions, seq_end, shard, h * 2 + shard, Tw)
        assert _set_mismatches(got, ref) == 0, f"mixed 262k h={h} shard={shard} mismatch!"
        lt = stats[-1][1]["loop_trips"]
        for wl, (wc, wrem, wp2) in enumerate(want):
            base = wl * 9
            assert lt[base] == wc and lt[base + 1] == wrem, f"h={h} wl={wl}: {lt[base:base + 9]}"
            assert lt[base + 2:base + 6] == [int(k == wp2) for k in (1, 2, 4, 8)], f"h={h} wl={wl}: {lt[base:base + 9]}"
            assert lt[base + 6] == wc and lt[base + 8] == 0, f"h={h} wl={wl}: {lt[base:base + 9]}"

    # Multi-tile check (nbt_w=2, RB=128) at NL=8192: b=0 shallow (1 chunk), b=1 deep (2 chunks) -> nch_wl=2 & exact match.
    NL2, T2, Tw2, W2 = 8192, 1024, 256, 4
    LB2 = NL2 // 8
    lbt2 = torch.stack([torch.arange(1, LB2 + 1, dtype=torch.int32) for _ in range(W2)], dim=0)
    pos2 = torch.cat([torch.arange(1000, 1000 + Tw2, dtype=torch.int32) for _ in range(W2)], dim=0)
    pos2[128:256] = torch.arange(40000, 40128, dtype=torch.int32)  # w0 b=1 requires chunk 2; b=0 is shallow!
    se2 = torch.full((W2,), 100000, dtype=torch.int32)
    q2 = (torch.randn(T2, 4, 128) * 0.5).to(torch.bfloat16)
    c2 = Q.to_pool_dtype((torch.randn(LB2 + 8, 8, 128) * 0.5).to(torch.bfloat16), torch.float8_e4m3fn)
    c2[0].zero_()
    aux2, nch2 = V2.build_front_v2_aux(pos2, se2, torch.tensor([1]), NL2, W2)
    st2 = []
    got2 = make_v27_cpu_kernels(stats_log=st2)["scores_topk"](
        q2.reshape(T2, 512), c2, V2.build_lbt_col(lbt2), aux2,
        torch.zeros((1, 1), dtype=torch.int32), torch.zeros((1, 1), dtype=torch.int32), nch2,
    )
    ref2 = V2.scores_topk_v2_ref(q2, c2, lbt2, pos2, se2, 1, 1, Tw2)
    assert _set_mismatches(got2, ref2) == 0, "nbt_w=2 RB=128 mismatch!"
    lt2 = st2[-1][1]["loop_trips"]
    assert lt2[:5] == [2, 0, 0, 1, 2] and lt2[5:] == [0, 0, 0, 0], f"nbt_w=2 trips={lt2}"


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


# ----------------------------------------------------------------------------- 7. Fused Prefill Merge+Gate (a2a)
def test_qsa_pf_pack_olm_and_merge_gate_a2a():
    """Verify `qsa_pf_pack_olm_s2` + `qsa_pf_merge_gate_a2a[_scaled]_s2` vs fp32 oracle (incl. empty rows with m=NEG,
    l=0, o=0)."""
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
        olm_a2a = torch.stack([olm0[shard], olm1[shard]], dim=0).contiguous()

        y_a2a = kernels["merge_gate_a2a"](olm_a2a, gate)
        y_ref = V27.merge_gate_v27_ref(o0, m0, l0, o1, m1, l1, gate, shard, v_scale=1.0)

        y_a2a_s = kernels["merge_gate_a2a_scaled"](olm_a2a, gate, vs_t)
        y_ref_s = V27.merge_gate_v27_ref(o0, m0, l0, o1, m1, l1, gate, shard, v_scale=vs_val)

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
    "case_name,C,T,window,starts,n_valids",
    [
        ("c16k_masked_chunk_a2a", 16384, 256, 128, [0, 8000], [128, 96]),
        ("c64k_hybrid_v2_tr10_a2a_zero_copy", 65536, 256, 128, [0, 32768], [128, 96]),
        ("c64k_hybrid_v2_tr10_a2a_w4", 65536, 256, 64, [100, 12000, 40000, 64000], [64, 64, 64, 32]),
    ],
)
def test_e2e_tp4_v27_vs_unsharded_qsa_prefill(case_name, C, T, window, starts, n_valids):
    """End-to-end 4-rank TP4 (kv_shards = 2) `prefill_front_v27 + prefill_back_v27` (Production Hybrid: `C=16k`
    masked_chunk + `C=65k` `v2_tr10` (stq K_ATTN_V2) zero-copy `pack_olm_rows` + `a2a` + packed `qkv_idx_proj`) vs
    unsharded `qsa.qsa_prefill`."""
    torch.manual_seed(2780 + C + sum(n_valids) + 1)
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

    rank_ws = [Q.prepare_qsa_weights(Q.shard_qsa_weights(w_full, r, TP)) for r in range(TP)]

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
        )
        y_part = V27.prefill_back_v27(
            q, gate, sel_gid, valid, sh_caches[r], positions, bt_sh,
            torch.tensor([s], dtype=torch.int64), rank_ws[r]["o_proj"],
            ag=ag_kv, rs=rs_kv, a2a=a2a_kv, window=window, seq_end=seq_end, kernels=kernels,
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
        diff = (y_got[rs] - y_ref[rs].float()).norm() / y_ref[rs].float().norm().clamp(min=1e-6)
        assert diff.item() < 2e-2, f"{case_name} w={w}: rel L2 error {diff.item():.4f} >= 0.02"


# ----------------------------------------------------------------------------- 8b. Engine config & program wiring
def test_engine_config_and_program_v27_wiring():
    """The 200M prefill kernel set (service/profiles.py PD_PREFILL_200M_IMPLS over engine/config.py PD_PREFILL_IMPLS,
    whose P/D default stays the window path) selects V2.7 (qsa_front / qsa_back "chunk_v27", qsa_prefill_attn
    "union_v27"); `EngineConfig` validation and `program.build_stages` stage generation for V2.7 Hybrid."""
    import types
    from merlin.serving.qwen3_8_flash_next.neuron.engine import config as eng_cfg
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as eng_prog
    from merlin.serving.qwen3_8_flash_next.service.profiles import PD_PREFILL_200M_IMPLS

    imp_def = eng_cfg.PD_PREFILL_IMPLS
    assert imp_def["qsa_front"] == "kv_once" and imp_def["qsa_prefill_attn"] == "union_pd"
    imp_v27 = dict(imp_def, **dict(PD_PREFILL_200M_IMPLS))
    assert imp_v27["qsa_front"] == "chunk_v27" and imp_v27["qsa_back"] == "chunk_v27"
    assert imp_v27["qsa_prefill_attn"] == "union_v27"

    ecfg = eng_cfg.EngineConfig(
        layers=(3,), world=16, tp=4, ep=16, dp_mode="split",
        tp_collective="reduce_scatter_all_gather", kv_shards=2,
        prefill_varlen="window", prefill_window=512, prefill_buckets=(2048,),
        context_buckets=(2048, 16384, 65536, 131072, 262144),
        impls=imp_v27, granularity="layer", union_pad_rows=True,  # the 200M prefill pools' pad-row mask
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

    # Also enforce static SDK 2.33 invariants on `qsa_prefill_v2_nki.py` (K_PREP_V2 rev 7, K_PLAN_V2 rev 2, K_ATTN_V2 rev 6)!
    v2_path = Path(__file__).resolve().parents[1] / "ops" / "qsa_prefill_v2_nki.py"
    v2_tree = ast.parse(v2_path.read_text())
    for node in ast.walk(v2_tree):
        if isinstance(node, ast.Attribute):
            if node.attr == "skip" and isinstance(node.value, ast.Attribute) and node.value.attr == "oob_mode":
                raise AssertionError(f"v2 L{node.lineno}: B07 violation: oob_mode.skip used!")
            if node.attr == "power" and isinstance(node.value, ast.Name) and node.value.id == "nl":
                raise AssertionError(f"v2 L{node.lineno}: B14 violation: nl.power used!")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            kw = {k.arg: ast.unparse(k.value) for k in node.keywords}
            if node.func.attr in ("tensor_scalar", "scalar_tensor_tensor"):
                op0, op1 = kw.get("op0", ""), kw.get("op1", "")
                if op0 and op1:
                    o0_bit = any(b in op0 for b in bit_ops)
                    o1_bit = any(b in op1 for b in bit_ops)
                    assert o0_bit == o1_bit, (
                        f"v2 L{node.lineno}: mixed arith/bitwise {node.func.attr}(op0={op0}, op1={op1})"
                    )
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "nisa" and "dst" in kw:
                assert ".view(" not in kw["dst"], f"v2 L{node.lineno}: .view(...) on dst= `{kw['dst']}`!"
            if node.func.attr == "fori_loop":
                assert not isinstance(node.args[2], ast.Lambda), f"v2 L{node.lineno}: lambda in nl.fori_loop!"

    v2_zero_alloc_closures = {
        "fast_win_body", "fb_win_body", "fallback_full_prep", "run_group", "load_lbt_dyn",
        "chunk", "body", "iteration", "front", "trip", "gather", "consts", "read_g", "read_next", "load_q",
    }
    found_v2_closures = set()
    for node in ast.walk(v2_tree):
        if isinstance(node, ast.FunctionDef) and node.name in v2_zero_alloc_closures:
            found_v2_closures.add(node.name)
            for call in ast.walk(node):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                    if call.func.attr == "ndarray":
                        kw = {k.arg: ast.unparse(k.value) for k in call.keywords}
                        assert kw.get("buffer") != "nl.sbuf", (
                            f"v2 L{call.lineno}: SBUF alloc inside loop body/helper `{node.name}`!"
                        )
                    if call.func.attr == "register_alloc":
                        raise AssertionError(
                            f"v2 L{call.lineno}: register_alloc inside loop body/helper `{node.name}`!"
                        )
    assert found_v2_closures == v2_zero_alloc_closures, f"Missing v2 closures: {v2_zero_alloc_closures - found_v2_closures}"


# ----------------------------------------------------------------------------- 9b. Round 3 T=4096 (W=8) tests
def test_t4096_w8_geometry_ok_and_mtp_cache_only():
    """Verify `T = 4096, W = 8, Tw = 512` geometry across all context buckets (`NL in {2048..32768}`), `NJ = 208 <= 512`
    support, `r_off` bounds, and `MTP_FRONT_KEY` `cache_only=True` bitwise cache parity at `W = 8`."""
    mod_v2 = load_v2_nki_module()
    for NL in (2048, 8192, 16384, 32768):
        assert V2.prefill_v2_ok(4096, 512, NL), f"V2 rejected T=4096, W=8, NL={NL}"
        assert V27.prefill_v27_ok(4096, 512, NL), f"V27 rejected T=4096, W=8, NL={NL}"
    assert V2.prefill_v2_ok(8192, 512, 32768)   # NJ = 416 <= 512
    assert not V2.prefill_v2_ok(16384, 512, 32768)  # NJ = 832 > 512

    assert V2.v2_geometry(4096, 8) == (512, 52, 52, 416)
    assert V2.v2_prep_geometry(4096, 8, 32768) == (416, 5136, 48)
    assert mod_v2.plan_v2_geometry(416, 48) == (208, 24, 1216, 4864)
    r_off = V27.build_v27_pack_r_off(4096, 8, "cpu")
    assert tuple(r_off.shape) == (32, 1) and int(r_off[-1].item()) + 128 <= 416 * V2.TR

    # MTP_FRONT_KEY (`cache_only=True`) at W = 8 (T = 512, Tw = 64, C = 16384): bit-identical cache writes & q/gate!
    torch.manual_seed(40961)
    T, Tw, W, C = 512, 64, 8, 16384
    LB = C // (Q.BLOCK_SIZE * 2)
    NBLK = W * LB + 8
    D_MODEL, D_HEAD = 2560, Q.HEAD_DIM
    lin = lambda o, i: (torch.randn(o, i) * (1.0 / i ** 0.5)).to(torch.bfloat16)
    ln = lambda n: (torch.randn(n) * 0.1).to(torch.bfloat16)
    w_full = {
        "q_proj": lin(Q.NUM_HEADS * 2 * D_HEAD, D_MODEL),
        "k_proj": lin(Q.NUM_KV_HEADS * D_HEAD, D_MODEL),
        "v_proj": lin(Q.NUM_KV_HEADS * D_HEAD, D_MODEL),
        "o_proj": lin(D_MODEL, Q.NUM_HEADS * D_HEAD),
        "q_norm": ln(D_HEAD), "k_norm": ln(D_HEAD),
        "idx_qk": lin(Q.IDX_HEADS * Q.IDX_DIM + Q.IDX_DIM, D_MODEL),
        "idx_q_ln": ln(Q.IDX_DIM), "idx_k_ln": ln(Q.IDX_DIM),
    }
    rw = Q.prepare_qsa_weights(Q.shard_qsa_weights(w_full, 0, 4))
    mk_cache = lambda: {
        "k": torch.zeros(NBLK, Q.BLOCK_SIZE, 1, D_HEAD, dtype=torch.bfloat16),
        "v": torch.zeros(NBLK, Q.BLOCK_SIZE, 1, D_HEAD, dtype=torch.bfloat16),
        "comp": torch.zeros(NBLK, Q.BLOCK_SIZE // Q.RATIO, 128, dtype=torch.bfloat16),
        "raw": torch.zeros(NBLK, Q.BLOCK_SIZE, 128, dtype=torch.bfloat16),
    }
    c_co, c_full = mk_cache(), mk_cache()
    bt = torch.stack([torch.arange(1 + w * LB, 1 + (w + 1) * LB, dtype=torch.int32) for w in range(W)], dim=0)
    starts = [w * 1024 for w in range(W)]
    positions = torch.cat([torch.arange(st, st + Tw, dtype=torch.int64) for st in starts], dim=0)
    seq_end = torch.tensor([starts[w] + (Tw if w < 7 else Tw // 2) for w in range(W)], dtype=torch.int64)
    x = (torch.randn(T, D_MODEL) * 0.3).to(torch.bfloat16)
    rope_tab = Q.make_rope_table(C + Tw)

    q_co, g_co, sel_co, _ = V27.prefill_front_v27(
        x, rw, c_co, rope_tab, positions, seq_end, bt, torch.tensor([0]),
        ag=None, ag_tp=None, tp_rank=torch.tensor([0]), window=Tw, cache_only=True,
    )
    q_fu, g_fu, _ = V27.prefill_front_v27_proj(
        x, rw, c_full, rope_tab, positions, seq_end, bt, torch.tensor([0]), window=Tw,
    )
    assert torch.equal(q_co, q_fu) and torch.equal(g_co, g_fu)
    for k in ("k", "v", "comp", "raw"):
        assert torch.equal(c_co[k], c_full[k]), f"cache_only mismatch on cache[{k!r}] at W=8"
    assert tuple(sel_co.shape) == (1, T, 1)


def test_t4096_w8_nj208_union_and_pack_merge_cpu():
    """EXACT production `T = 4096, W = 8, Tw = 512, NL = 2048` (`NTP = 416, NJ = 208 > 128 -> NBJ = 2`) through:
      - `K_PREP_V2` rev 7 (`nl.fori_loop(0, 4)` whole-window loop, `(NW, ...)` views, padded window 7)
      - `K_PLAN_V2` rev 2 (block-chunked `NBJ = 2` carry across `j = 127 -> 128` + odd `NJ = 129` `bj = 1` check!)
      - `K_ATTN_V2` rev 6 (**FP8 E4M3** KV pools with double-buffered `kj_bf[2]` + `vec` evicts!)
      - `qsa_pf_pack_olm_rows_s2` (`NTB = 32`, bitwise vs `pack_olm`) + `qsa_pf_merge_gate_a2a_scaled_s2` (`NTB = 16`)."""
    torch.manual_seed(40962)
    T, Tw, W, NL = 4096, 512, 8, 2048
    LB = NL // 8
    NBLK = LB + 16
    starts = [0, 2000, 4000, 8000, 14000, 10000, 6000, 12000]
    positions = torch.cat([torch.arange(st, st + Tw, dtype=torch.int32) for st in starts], dim=0)
    seq_end = torch.tensor([starts[w] + (Tw if w < 7 else 256) for w in range(W)], dtype=torch.int32)
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) * 3 + w * 7) % (NBLK - 1) + 1 for w in range(W)], dim=0)

    # Construct sel_gid so window 4 (tiles 208..259, straddling j = 127 -> 128 at t = 254..257!) has multi-trip
    # (>256 unique shard-1 groups -> 2..3 trips/tile) across BOTH pid=0 and pid=1!
    sel_gid = torch.full((T, 512), V2.INVALID_GID, dtype=torch.int32)
    lg_all = torch.arange(NL, dtype=torch.int32)
    gid_s1 = ((lg_all >> 3) << 4) | 8 | (lg_all & 7)
    for w in range(W):
        for i in range(Tw):
            r = w * Tw + i
            p = int(positions[r].item())
            ng = (p + 1) // 4
            if w == 4:
                # 10 rows per tile cover 400..520 unique shard-1 groups -> 2..3 trips/tile across j=127 -> 128!
                off = ((i % 10) * 44) % 1200
                sel_gid[r, :128] = gid_s1[off:off + 128]
            else:
                kv = min(192, ng)
                if kv > 0:
                    base = max(0, ng - kv)
                    sel_gid[r, :kv] = torch.arange(base, base + kv, dtype=torch.int32)
    # Put junk in padded tail of window 7 to prove pad masking works inside rev 7 window loop
    sel_gid[7 * Tw + 256:, :64] = gid_s1[:64]

    k_pool = Q.to_pool_dtype((torch.randn(NBLK, 32, 1, 256) * 0.25).to(torch.bfloat16), torch.float8_e4m3fn)
    v_pool = Q.to_pool_dtype((torch.randn(NBLK, 32, 1, 256) * 0.25).to(torch.bfloat16), torch.float8_e4m3fn)
    k_pool[0].zero_()
    v_pool[0].zero_()
    q12 = (torch.randn(T, 12, 256) * 0.5).to(torch.bfloat16)

    stats = []
    kernels = make_v27_cpu_kernels(stats_log=stats)
    shard = 1
    sh_t = torch.tensor([[shard]], dtype=torch.int32)
    q_tiles, pbase = V2.v2_back_glue(q12, positions, sh_t, W, k_scale=Q.KV_K_SCALE)

    rec, ucnt = kernels["v2_union_prep"](sel_gid, lbt, positions.view(T, 1), seq_end.view(W, 1), sh_t)
    assert stats[-1][1]["loop_trips"] == [4, 0], f"K_PREP_V2 rev 7 expected [4 wins/NC, 0 fb], got {stats[-1][1]['loop_trips']}"
    _rec_ref, ucnt_ref = V2.union_prep_v2_ref(sel_gid, lbt, positions, seq_end, shard)
    assert torch.equal(ucnt, ucnt_ref), "K_PREP_V2 rev 7 ucnt mismatch at T=4096, W=8!"
    # Confirm multi-trip tiles straddle j=127..128 (tiles 254..257) on BOTH pid=0 & pid=1
    assert (ucnt[254:258, 0] > 256).all(), f"Expected multi-trip tiles across j=127..128, got {ucnt[254:258, 0].tolist()}"

    recG, metaF, Vf, n_iter = kernels["v2_union_plan"](rec, ucnt, pbase)
    assert int(n_iter.item()) > 0
    o_raw, mlo_raw = kernels["v2_union_attn_stq"](q_tiles, k_pool, v_pool, recG, metaF, Vf, n_iter)
    m_raw, l_raw = V2.unpack_ml(mlo_raw)
    N_pad = o_raw.shape[0] * V2.TR
    o_pad = o_raw.reshape(N_pad, 12, 256)
    m_pad = m_raw.reshape(N_pad, 12)
    l_pad = l_raw.reshape(N_pad, 12)

    o_got = V2.v2_real_rows(o_pad, T, W)
    m_got = V2.v2_real_rows(m_pad, T, W)
    l_got = V2.v2_real_rows(l_pad, T, W)
    o_ref, m_ref, l_ref = V27.union_attn_v27_ref(
        q12, k_pool, v_pool, lbt, positions, seq_end, sel_gid, shard, W, k_scale=Q.KV_K_SCALE,
    )
    pad_m = positions >= seq_end.repeat_interleave(Tw)
    assert (l_got[pad_m] == 0.0).all() and (o_got[pad_m] == 0.0).all() and (m_got[pad_m] <= -1e28).all()
    vis = (~pad_m)[:, None] & (l_ref > 0)
    m_err = (m_got[vis] - m_ref[vis]).abs().max().item()
    on_g = o_got / l_got.clamp_min(1e-30)[..., None]
    on_r = o_ref / l_ref.clamp_min(1e-30)[..., None]
    o_err = ((on_g - on_r)[vis].norm(dim=-1) / on_r[vis].norm(dim=-1).clamp_min(1e-6)).max().item()
    assert m_err < 5e-3 and o_err < 1.5e-2, f"T=4096 W=8 FP8 K_ATTN_V2 (stq) err: m={m_err} o={o_err}"

    # Zero-copy `qsa_pf_pack_olm_rows_s2` (NTB=32) + `qsa_pf_merge_gate_a2a_scaled_s2` (NTB=16) at T=4096!
    r_off = V27.build_v27_pack_r_off(T, W, "cpu")
    olm_rows = kernels["pack_olm_rows"](o_pad, m_pad, l_pad, r_off)
    olm_dense = kernels["pack_olm"](o_got.contiguous(), m_got.contiguous(), l_got.contiguous())
    assert torch.equal(olm_rows, olm_dense), "T=4096 pack_olm_rows != pack_olm!"
    gate = (torch.randn(T, 6, 256) * 1.2).to(torch.bfloat16)
    olm_pair = torch.stack([olm_rows[shard], olm_rows[shard]], dim=0).contiguous()
    vs_t = torch.tensor([[Q.KV_V_SCALE]], dtype=torch.float32)
    y_got = kernels["merge_gate_a2a_scaled"](olm_pair, gate, vs_t)
    y_ref = V27.merge_gate_v27_ref(o_got, m_got, l_got, o_got, m_got, l_got, gate, shard, v_scale=Q.KV_V_SCALE)
    rel = (y_got.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6)
    assert rel.item() < 5e-3 and (y_got[pad_m] == 0).all(), f"T=4096 merge_gate_a2a_scaled rel={rel.item()}"

    # Edge check: odd NJ = 129 (NTP = 258, NW = 3, NBJ = 2 with bj = 1 -> bj_e = 2 even-padding!)
    NTP_odd, RT_odd = 258, 20
    rec_o = torch.zeros((NTP_odd * RT_odd, 3 * 128), dtype=torch.int32)
    rec_o[:, 0::3] = V2.PADROW
    ucnt_o = torch.full((NTP_odd, 1), 100, dtype=torch.int32)
    ucnt_o[254:258, 0] = 300  # 2 trips on tiles 254..257 (j=127 & j=128!)
    pbase_o = torch.zeros((1, 3), dtype=torch.float32)
    _rg_o, mf_o, _vf_o, ni_o = kernels["v2_union_plan"](rec_o, ucnt_o, pbase_o)
    # Each NC has 127 tiles x 1 trip + 2 tiles x 2 trips = 131 trips -> n_iter = ceil(131 / 4) = 33
    assert int(ni_o.item()) == 33, f"Odd NJ=129 n_iter={int(ni_o.item())} != 33"
    # Verify tile 256 (pid=0, j=128) & tile 257 (pid=1, j=128) appear with exact 2 trips (keep=0 then keep=1, sink then tile)
    NIT_o = mf_o.shape[0] // 2
    mf0 = mf_o[:NIT_o].reshape(-1, 4)[:131]
    mf1 = mf_o[NIT_o:].reshape(-1, 4)[:131]
    assert mf0[129:131, 0].tolist() == [256, 256] and mf0[129:131, 1].tolist() == [0, 1]
    assert mf0[129:131, 2].tolist() == [NTP_odd, 256]
    assert mf1[129:131, 0].tolist() == [257, 257] and mf1[129:131, 1].tolist() == [0, 1]
    assert mf1[129:131, 2].tolist() == [NTP_odd, 257]


def test_t4096_front_nw2_and_b2_emit_cpu():
    """Verify multi-window `nw = 2` hoisting + halved `x_h` (`x_row` reset per `wl`) in `K_SA_V27` (incl. `>512`-way tie
    fallback on `wl = 1`!) and `K_SA_V2` (`NL = 2048 & 8192`), PLUS exact `T = 4096` `K_B2_EMIT_V2` (`G = 4`)."""
    torch.manual_seed(40963)
    # 1. K_SA_V27 & K_SA_V2 with nw = 2 (T = 512, W = 8, Tw = 64 -> Th = 256, Thp = 128, nw = 2!)
    T, Tw, W = 512, 64, 8
    for NL, use_v27, comp_fp8 in ((8192, True, True), (2048, False, False), (8192, False, False)):
        LB = NL // 8
        NBLK = 2 * LB + 8 if use_v27 else LB + 8
        starts = [36000 + w * 2000 if NL == 8192 else 2000 + w * 400 for w in range(W)]
        positions = torch.cat([torch.arange(st, st + Tw, dtype=torch.int32) for st in starts], dim=0)
        seq_end = torch.tensor([starts[w] + Tw for w in range(W)], dtype=torch.int32)
        if use_v27:
            # Disjoint physical blocks (adjacent pairing): wl=0 (win 0, 1) tie-free; win 2 (wl=1, pid=0) >512-way tie!
            lbt_rows = [torch.arange(1, LB + 1, dtype=torch.int32) for _ in range(W)]
            lbt_rows[2] = torch.arange(LB + 1, 2 * LB + 1, dtype=torch.int32)
            lbt = torch.stack(lbt_rows, dim=0)
        else:
            lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) + w * 5) % (NBLK - 1) + 1 for w in range(W)], dim=0)
        q_idx = (torch.randn(T, 4, 128) * 0.4).to(torch.bfloat16)
        comp_bf = (torch.randn(NBLK, 8, 128) * 0.4).to(torch.bfloat16)
        comp_bf[0].zero_()
        if use_v27:
            comp_bf[LB + 1:2 * LB + 1].fill_(1.0)
            q_idx[2 * Tw + 1].fill_(1.0)
        cdt = torch.float8_e4m3fn if comp_fp8 else torch.bfloat16
        comp = Q.to_pool_dtype(comp_bf, cdt)

        stats_k = []
        kernels = make_v27_cpu_kernels(stats_log=stats_k)
        lbt_col = V2.build_lbt_col(lbt)
        aux, nch = V2.build_front_v2_aux(positions, seq_end, torch.tensor([0]), NL, W)
        ro = torch.zeros((1, 1), dtype=torch.int32)
        wo = torch.zeros((1, 1), dtype=torch.int32)
        kname = "scores_topk" if use_v27 else "v2_scores_topk"
        got = kernels[kname](q_idx.reshape(T, 512), comp, lbt_col, aux, ro, wo, nch)
        if not use_v27:
            got = got.reshape(T, 512)
        ref = V2.scores_topk_v2_ref(q_idx, comp, lbt, positions, seq_end, 0, 0, Tw)
        assert _set_mismatches(got, ref) == 0, f"{kname} nw=2 NL={NL} fp8={comp_fp8} mismatch!"
        if use_v27:
            # Verify nch==2 multi-chunk, wl=0 had 0 fallback (lt[6]==0) AND wl=1 triggered synced fallback (lt[13]==1)!
            lt_sa = stats_k[-1][1]["loop_trips"]
            assert lt_sa[0] == 2 and lt_sa[6] == 0 and lt_sa[7] == 2 and lt_sa[13] == 1, (
                f"Expected nch=2, wl=0 fb=0 & wl=1 fb=1, got {lt_sa[:16]}"
            )

    # 2. K_B2_EMIT_V2 at EXACT T = 4096 (cand_all [8192, 512], RQ = 1024, Pp = 512, G = 4!)
    T4 = 4096
    Th4 = T4 // 2
    cand_all = torch.zeros((2 * T4, 512), dtype=torch.float32)
    g0 = torch.arange(512, dtype=torch.int32)
    g0_true = ((g0 >> 3) << 4) | (g0 & 7)
    g1_true = g0_true + 8
    cand_all[:Th4] = torch.randn(Th4, 512)
    cand_all[Th4:T4] = g0_true.float().unsqueeze(0).expand(Th4, 512)
    cand_all[T4:T4 + Th4] = torch.randn(Th4, 512)
    cand_all[T4 + Th4:] = g1_true.float().unsqueeze(0).expand(Th4, 512)
    # Inject short (<512) rows & exact cross-shard score ties
    cand_all[0, 200:] = V2.NEG
    cand_all[T4, 150:] = V2.NEG
    cand_all[5, :300] = 2.5
    cand_all[T4 + 5, :300] = 2.5
    kernels = make_v27_cpu_kernels()
    for shard in (0, 1):
        qoff = torch.tensor([[shard * (T4 // 4)]], dtype=torch.int32)
        got_s = kernels["count_emit"](cand_all, qoff)
        ref_s = V2.count_emit_v2_ref(cand_all, shard)
        for r in range(T4 // 4):
            assert set(got_s[r].tolist()) == set(ref_s[r].tolist()), f"K_B2 T=4096 shard={shard} row={r} mismatch"


@pytest.mark.parametrize(
    "case_name,C,starts,n_valids",
    [
        ("w8_c16k_masked_chunk_a2a", 16384, [0, 1000, 3000, 6000, 9000, 12000, 14000, 15000],
         [128, 128, 128, 128, 128, 128, 0, 64]),
        ("w8_c64k_hybrid_v2_tr10_a2a", 65536, [0, 4096, 12000, 24000, 36000, 48000, 56000, 62000],
         [128, 128, 128, 128, 128, 128, 128, 64]),
    ],
)
def test_e2e_tp4_v27_w8_hybrid(case_name, C, starts, n_valids):
    """End-to-end 4-rank TP4 V2.7 Hybrid at `W = 8` (`T = 1024, Tw = 128` -> `nw = 2` in `K_SA`, `4` wins/NC in
    `K_PREP_V2` rev 7, `NW = 8` in `masked_chunk`, `pack_olm_rows`, `a2a`, packed `qkv_idx_proj`) vs unsharded QSA."""
    test_e2e_tp4_v27_vs_unsharded_qsa_prefill(
        case_name=case_name, C=C, T=1024, window=128, starts=starts, n_valids=n_valids,
    )


# ------------------------------------------------------------------------ 10. Real nki.simulate over the served kernels
def test_real_nki_simulate_v27_self_test():
    """Run the start-up self-test under real `nki.simulate(nki.jit(fn))[2]` over the served V2.7 NKI kernels (BF16 &
    FP8)."""
    nki = pytest.importorskip("nki")
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_back_stq_nki as KS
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
        "v2_union_attn_stq": _sim(KS.qsa_prefill_v2_union_attn_stq),
        "sel_to_gb": _sim(K27.qsa_pf_sel_to_gb_s2),
        "masked_chunk": _sim(K27.qsa_pf_masked_chunk_s2),
        "pack_olm": _sim(K27.qsa_pf_pack_olm_s2),
        "pack_olm_rows": _sim(K27.qsa_pf_pack_olm_rows_s2),
        "merge_gate_a2a": _sim(K27.qsa_pf_merge_gate_a2a_s2),
        "merge_gate_a2a_scaled": _sim(K27.qsa_pf_merge_gate_a2a_scaled_s2),
    }
    # 1. C = 16k (NL=2048, T=256, window=128): exercises sel_to_gb rev 2 + masked_chunk + merge_gate!
    V27.prefill_v27_self_test("cpu", NL=2048, T=256, window=128, shard=1, kernels=sim_kernels, strict=True, mode="hybrid")
    # 2. C = 65k (NL=8192, T=256, window=128): hybrid V2.6 TR=10 + zero-copy pack_olm_rows + K_SA_V27 (BF16 & FP8)!
    V27.prefill_v27_self_test("cpu", NL=8192, T=256, window=128, shard=0, kernels=sim_kernels, strict=True, mode="hybrid")
    V27.prefill_v27_self_test("cpu", NL=8192, T=256, window=128, shard=1, kernels=sim_kernels, strict=True,
                              kv_dtype=torch.float8_e4m3fn, comp_dtype=torch.float8_e4m3fn, mode="hybrid")
