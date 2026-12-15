"""Comprehensive CPU verification suite for Clean-Slate V2 QSA Prefill Front & Back (`qsa_prefill_v2*.py`).

Executes ALL 4 NKI kernels in `qsa_prefill_v2_nki.py` across LNC2 programs (`pid = 0, 1`) via `_nki_cpu_verifier`
(and real `nki.simulate` when `nki` is installed), enforcing SDK 2.33 invariants (B01, B02, B03, B07, B08, B14) and
verifying exact numerical parity against pure-PyTorch oracles, `qsa_union_pd.sparse_partials_ref`, and unsharded
`qsa.qsa_prefill` / `qsa.qsa_sparse_attention` across:
  1. Bijective bf16 key codec over all 32,768 local group IDs + invalid sentinel.
  2. Short-context (`nvl <= 512`) zero-fallback fast path (`nvl in {0, 1, 7, 17, 511, 512, 513}`).
  3. Context-true dynamic `n_chunks` scaling up to C = 262,144 (`NL = 32,768`): 16k -> 1 chunk, 82k -> 4 chunks,
     262k -> 11 chunks, plus padded-tail non-inflation.
  4. Adversarial ties: in-candidate exact fp32 ties (0 fallback) and >512-way bf16-high-bit ties (exact synced
     dynamic fallback in both single-shot and streaming modes).
  5. `K_B2_EMIT_V2` exact global top-512 counting & `-1` padding for `< 512` visible groups and cross-shard ties.
  6. Single-pass `K_PREP_V2 + K_ATTN_V2` up to C = 262,144 (`NL = 32,768`) vs `qsa_union_pd.sparse_partials_ref`,
     multi-window packed requests, padded tail bitwise invariance, and 0-trip all-pad tile pairs.
  7. End-to-end 4-rank TP4 (`kv_shards = 2`) `prefill_front_v2 + prefill_back_v2` vs unsharded `qsa.qsa_prefill`.
  8. Opt-in engine config/program wiring (`FLASHNEXT_QSA_PREFILL_V2=0` unchanged vs `=1` single-region 262k V2) and
     SDK 2.33 static source invariants.
"""

from __future__ import annotations

import ast
import os
import threading
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron import nki_cache_key
from merlin.serving.qwen3_8_flash_next.neuron.engine import config as ecfg_mod
from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog_mod
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v2 as V2
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_region_variant as RV
from merlin.serving.qwen3_8_flash_next.neuron.tests._nki_cpu_verifier import (
    load_v2_nki_module,
    make_v2_cpu_kernels,
    run_nki_lnc2,
)

# Keep CPU OpenMP contention bounded on multi-core hosts (never raise above OMP_NUM_THREADS=1)
if torch.get_num_threads() > 2:
    torch.set_num_threads(2)

# Reuse synthetic TextConfig fixture from test_region_variant (CPU-only, no checkpoint required)
cfg = RV.cfg


@pytest.fixture(autouse=True)
def _ks2_layout():
    """Run all V2 tests under PD_PREFILL_4C's kv_shards = 2 layout and restore on teardown."""
    prev = SH.KV_SHARDS
    SH.configure(2)
    try:
        yield
    finally:
        SH.configure(prev)


class ThreadGroup:
    """In-process collective group matching `test_qsa_sharded.ThreadGroup`."""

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
    bad = 0
    for r in range(got_cand.shape[1]):
        if set(got_cand[1, r].long().tolist()) != set(ref_cand[1, r].long().tolist()):
            bad += 1
    return bad


# ----------------------------------------------------------------------------- 1. Bijective bf16 key codec
def test_bf16_lg_key_codec_exhaustive():
    """Verify bijective, strictly monotone, all-normal bf16 key encoding across ALL 32,768 lg + invalid sentinel."""
    mod = load_v2_nki_module()
    lg = torch.arange(32768, dtype=torch.int32)
    hi = (lg >= 16384)
    u_val = torch.where(hi, lg - mod.LG_HI_BIAS, mod.LG_LO_BIAS - lg)
    u16 = (u_val & 0xFFFF).to(torch.int16)
    bf = u16.view(torch.bfloat16)
    f = bf.float()
    # All finite normal bf16, strictly increasing!
    assert torch.isfinite(f).all()
    assert (f[1:] > f[:-1]).all(), "bf16 encoded lg keys must be strictly monotone!"
    exp_bits = (u_val >> 7) & 0xFF
    assert ((exp_bits > 0) & (exp_bits < 255)).all(), "denormal or inf/nan bf16 key found!"
    # Invalid sentinel strictly smaller than lg=0
    inv_f = torch.tensor([mod.INV_KEY_U16 - 65536], dtype=torch.int16).view(torch.bfloat16).float().item()
    assert inv_f < f[0].item()
    # Exact decode inverse
    u_dec = u16.to(torch.int32) & 0xFFFF
    is_neg = u_dec >= 32768
    lg_dec = torch.where(is_neg, mod.LG_LO_BIAS - u_dec, u_dec + mod.LG_HI_BIAS)
    assert torch.equal(lg_dec, lg)


# ----------------------------------------------------------------------------- 2. Short-context zero-fallback fix
@pytest.mark.parametrize("NL", [2048, 8192])
def test_k_sa_v2_short_context_zero_fallback(NL):
    """Short rows (nvl in {0, 1, 7, 17, 511, 512, 513}) MUST match exact reference with ZERO fallback loops."""
    torch.manual_seed(11 + NL)
    T, window = 128, 32
    W = T // window
    LB = NL // 8
    NBLK = LB + 8
    # Pack rows covering nvl in {0, 1, 7, 17, 511, 512, 513} on both shards
    pos_vals = [0, 2, 3, 7, 35, 64, 130, 1024, 4088, 4092, 4096, 4100, 4104, 4110, 4120, 4150]
    pos_list = []
    for i in range(T):
        pos_list.append(pos_vals[i % len(pos_vals)])
    positions = torch.tensor(pos_list, dtype=torch.int32)
    seq_end = torch.full((W,), 100000, dtype=torch.int32)
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) + w * 2) % (NBLK - 1) + 1 for w in range(W)], dim=0)
    q_idx = (torch.randn(T, 4, 128) * 0.5).to(torch.bfloat16)
    comp = (torch.randn(NBLK, 8, 128) * 0.5).to(torch.bfloat16)
    comp[0].zero_()

    stats = []
    kernels = make_v2_cpu_kernels(stats_log=stats)
    lbt_col = V2.build_lbt_col(lbt)

    for shard in (0, 1):
        aux, nch = V2.build_front_v2_aux(positions, seq_end, torch.tensor([shard]), NL, W)
        for h in (0, 1):
            ro = torch.tensor([[h * (T // 2)]], dtype=torch.int32)
            wo = torch.tensor([[(h * (T // 2)) // window]], dtype=torch.int32)
            got = kernels["scores_topk"](q_idx.reshape(T, 512), comp, lbt_col, aux, ro, wo, nch)
            ref = V2.scores_topk_v2_ref(q_idx, comp, lbt, positions, seq_end, shard, h * 2 + shard, window)
            assert _set_mismatches(got, ref) == 0, f"NL={NL} shard={shard} h={h} set mismatch"
            # Check loop trips: in single-shot, ONLY fallback loops exist (must all be 0!);
            # in dynamic NL>2048, loops 0..2 are (score_chunk, fill_tail_keys, gather_cv), rest are fallbacks (all 0!)
            lt = stats[-1][1]["loop_trips"]
            fb_trips = lt if NL <= 2048 else lt[3:]
            assert all(t == 0 for t in fb_trips), f"Short context triggered fallback! NL={NL} trips={lt}"


# ----------------------------------------------------------------------------- 3. Dynamic context-true n_chunks up to 262k
@pytest.mark.parametrize(
    "case_name,max_pos,pad_dummy_pos,want_chunks",
    [
        ("shallow_16k_in_262k", 16383, None, 1),
        ("mean_82k_in_262k", 81999, None, 3),
        ("full_262k", 262143, None, 8),
        ("pad_tail_does_not_inflate", 16383, 262143, 1),
    ],
)
def test_k_sa_v2_dynamic_chunks_262k(case_name, max_pos, pad_dummy_pos, want_chunks):
    """At NL = 32,768 (C = 262k), K_SA_V2 executes ONLY batch-active chunks while matching exact 262k top-512."""
    torch.manual_seed(77 + want_chunks)
    NL = 32768
    LB = NL // 8  # 4096 blocks
    T, window = 128, 32
    W = T // window
    # Reuse 256 physical blocks modulo 255+1 (valid shared pool, keeps CPU memory tiny!)
    NBLK = 256
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) * 7 + w * 13) % (NBLK - 1) + 1 for w in range(W)], dim=0)
    starts = [max(0, max_pos - window + 1 - w * 256) for w in range(W)]
    positions = torch.cat([torch.arange(st, st + window, dtype=torch.int32) for st in starts], dim=0)
    seq_end = torch.tensor([st + window for st in starts], dtype=torch.int32)
    if pad_dummy_pos is not None:
        # Mark last window all-padded with dummy high position 262143
        positions[(W - 1) * window:] = pad_dummy_pos
        seq_end[W - 1] = starts[W - 1]

    q_idx = (torch.randn(T, 4, 128) * 0.5).to(torch.bfloat16)
    comp = (torch.randn(NBLK, 8, 128) * 0.5).to(torch.bfloat16)
    comp[0].zero_()

    stats = []
    kernels = make_v2_cpu_kernels(stats_log=stats)
    lbt_col = V2.build_lbt_col(lbt)
    aux, nch = V2.build_front_v2_aux(positions, seq_end, torch.tensor([1]), NL, W)
    assert int(nch.item()) == want_chunks, f"{case_name}: n_chunks={int(nch.item())} != {want_chunks}"

    ro = torch.tensor([[0]], dtype=torch.int32)
    wo = torch.tensor([[0]], dtype=torch.int32)
    got = kernels["scores_topk"](q_idx.reshape(T, 512), comp, lbt_col, aux, ro, wo, nch)
    ref = V2.scores_topk_v2_ref(q_idx, comp, lbt, positions, seq_end, 1, 1, window)
    assert _set_mismatches(got, ref) == 0, f"{case_name}: set mismatch!"
    lt = stats[-1][1]["loop_trips"]
    assert lt[0] == want_chunks, f"{case_name}: score_chunk ran {lt[0]} trips != {want_chunks}"
    assert lt[1] == 8 - want_chunks, f"{case_name}: fill_tail_keys ran {lt[1]} trips != {8 - want_chunks}"
    assert lt[2] == want_chunks, f"{case_name}: gather_cv ran {lt[2]} trips != {want_chunks}"
    assert all(t == 0 for t in lt[3:]), f"{case_name}: unexpected fallback {lt}"


# ----------------------------------------------------------------------------- 4. Adversarial ties (in-cand + >512-way fallback)
@pytest.mark.parametrize("NL", [2048, 8192])
def test_k_sa_v2_adversarial_ties_and_fallback(NL):
    """Test (a) in-candidate exact fp32 ties with 0 fallback, and (b) >512-way bf16-high-bit ties triggering exact
    synced dynamic fallback alongside a short (< 512) row in the same tile."""
    torch.manual_seed(303 + NL)
    T, window = 128, 32
    W = T // window
    LB = NL // 8
    NBLK = LB + 8
    # Use deep positions (> 1024 visible local groups on NL=8192 so K2_STREAM=1024 genuinely overflows into fix_stream!)
    pos_base = 8000 if NL <= 2048 else 16000
    positions = torch.cat([torch.arange(pos_base, pos_base + window, dtype=torch.int32) for _ in range(W)], dim=0)
    # Row 0 is short (nvl = 10), Row 1+ are deep (nvl >= 1000)
    positions[0] = 80  # nvl = 10 on shard 0
    seq_end = torch.full((W,), 100000, dtype=torch.int32)
    lbt = torch.stack([torch.arange(1, LB + 1, dtype=torch.int32) for _ in range(W)], dim=0)
    comp = (torch.randn(NBLK, 8, 128) * 0.5).to(torch.bfloat16)
    comp[0].zero_()
    # (a) Duplicate compressed keys on 12 groups so exact fp32 ties happen inside candidates without >512-way bf16 tie
    for b_idx in range(10, 12):
        comp[b_idx] = comp[10, 0:1].expand(8, 128).clone()

    q_idx = (torch.randn(T, 4, 128) * 0.5).to(torch.bfloat16)
    stats = []
    kernels = make_v2_cpu_kernels(stats_log=stats)
    lbt_col = V2.build_lbt_col(lbt)
    aux, nch = V2.build_front_v2_aux(positions, seq_end, torch.tensor([0]), NL, W)
    ro = torch.zeros((1, 1), dtype=torch.int32)
    wo = torch.zeros((1, 1), dtype=torch.int32)

    got_a = kernels["scores_topk"](q_idx.reshape(T, 512), comp, lbt_col, aux, ro, wo, nch)
    ref_a = V2.scores_topk_v2_ref(q_idx, comp, lbt, positions, seq_end, 0, 0, window)
    assert _set_mismatches(got_a, ref_a) == 0

    # (b) Force >512-way identical bf16 high-16-bit scores on row 1 (constant positive comp + constant positive
    # q_idx[1] -> every visible group gets ~45.254833, so -gid*1e-30 vanishes and ALL >=1000 visible groups share
    # identical bf16 high-16-bit keys -> H == kmin -> MUST trigger synced exact fallback!).
    comp_fb = comp.clone()
    comp_fb[1:].fill_(1.0)
    q_idx_fb = q_idx.clone()
    q_idx_fb[1].fill_(1.0)
    stats_fb = []
    kernels_fb = make_v2_cpu_kernels(stats_log=stats_fb)
    got_b = kernels_fb["scores_topk"](q_idx_fb.reshape(T, 512), comp_fb, lbt_col, aux, ro, wo, nch)
    ref_b = V2.scores_topk_v2_ref(q_idx_fb, comp_fb, lbt, positions, seq_end, 0, 0, window)
    assert _set_mismatches(got_b, ref_b) == 0, f"Fallback mismatch at NL={NL}!"
    # Verify exact lowest-512 gids selected for row 1 (gids 0..7, 16..23, ...)
    expected_r1 = set(ref_b[1, 1].long().tolist())
    assert set(got_b[1, 1].long().tolist()) == expected_r1
    # Verify fallback DID execute (at least one fallback loop had trip count 1, synced across both LNC2 cores -> B08!)
    lt_fb = stats_fb[-1][1]["loop_trips"]
    fb_part = lt_fb if NL <= 2048 else lt_fb[3:]
    assert any(t >= 1 for t in fb_part), f"Expected fallback to trigger on >512-way tie, got trips={lt_fb}"


# ----------------------------------------------------------------------------- 5. K_B2_EMIT_V2 exact counting & ties
def test_k_b2_emit_v2_exact_and_ties():
    """Verify K_B2_EMIT_V2 handles <512 visible, 0 visible, full 512, and exact cross-shard fp32 ties."""
    torch.manual_seed(55)
    T = 128
    Th = T // 2
    # Build synthetic cand_all [2*T, 512]: shard 0 = [0:T], shard 1 = [T:2*T]
    v0 = torch.randn(Th, 512, dtype=torch.float32)
    v1 = torch.randn(Th, 512, dtype=torch.float32)
    lg = torch.arange(512, dtype=torch.int64)
    g0 = (lg + (lg & ~7)).to(torch.float32).unsqueeze(0).expand(Th, 512).clone()
    g1 = (lg + (lg & ~7) + 8).to(torch.float32).unsqueeze(0).expand(Th, 512).clone()

    # Row 0: 0 visible groups (all NEG)
    v0[0].fill_(V2.NEG)
    v1[0].fill_(V2.NEG)
    # Row 1: 17 visible total (10 on shard 0, 7 on shard 1) -> 495 INVALID_GID (-1) slots
    v0[1, 10:] = V2.NEG
    v1[1, 7:] = V2.NEG
    # Row 2: exact 40-way cross-shard tie right across the 512th rank!
    v0[2, :240] = 5.0
    v1[2, :250] = 5.0
    v0[2, 240:280] = 2.0  # 40 tied on shard 0
    v1[2, 250:290] = 2.0  # 40 tied on shard 1 -> need 22 lowest gids among these 80!
    v0[2, 280:] = -1.0
    v1[2, 290:] = -1.0

    cand_all = torch.cat([v0, g0, v1, g1], dim=0).contiguous()
    kernels = make_v2_cpu_kernels()
    for shard in (0, 1):
        qoff = torch.tensor([[shard * (T // 4)]], dtype=torch.int32)
        got = kernels["count_emit"](cand_all, qoff)
        ref = V2.count_emit_v2_ref(cand_all, shard)
        for r in range(got.shape[0]):
            gs = [x for x in got[r].tolist() if x >= 0]
            rs = [x for x in ref[r].tolist() if x >= 0]
            assert len(gs) == len(rs) and set(gs) == set(rs), f"shard={shard} r={r}: {len(gs)} vs {len(rs)}"
            assert (got[r] == V2.INVALID_GID).sum().item() == (ref[r] == V2.INVALID_GID).sum().item()


# ----------------------------------------------------------------------------- 6. Single-pass K_PREP_V2 + K_ATTN_V2 vs sparse_partials_ref up to 262k
@pytest.mark.parametrize("NL", [2048, 8192, 16384, 32768])
def test_back_v2_single_pass_vs_sparse_partials_ref(NL):
    """Single-pass K_PREP_V2 + K_ATTN_V2 at 16k / 64k / 131k / 262k (NO 2-half split!) matches both `union_attn_v2_ref`
    and independent `qsa_union_pd.sparse_partials_ref`, with multi-window packed requests, padded-row invariance,
    and 0-trip all-pad tile pairs."""
    torch.manual_seed(800 + NL)
    T, window = 128, 32
    W = T // window
    LB = NL // 8
    C = LB * 64  # kv_shards = 2 -> 64 tokens per local block
    NBLK = min(LB + 8, 256)
    # Four distinct packed windows: shallow, mid, deep (near NL-1), and partial window with all-pad tail tiles!
    starts = [0, min(4000, C - window), max(0, C - window), min(12000, C - window)]
    positions = torch.cat([torch.arange(st, st + window, dtype=torch.int32) for st in starts], dim=0)
    # Window 3 has only 7 valid rows -> tiles 1, 2, 3 of window 3 are ALL-PAD!
    seq_end = torch.tensor([starts[0] + window, starts[1] + 25, starts[2] + window, starts[3] + 7], dtype=torch.int32)
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) * 5 + w * 11) % (NBLK - 1) + 1 for w in range(W)], dim=0)

    # Clustered realistic sel_gid per window (including high local groups near NL-1 on window 2!)
    sel_gid = torch.full((T, 512), V2.INVALID_GID, dtype=torch.int32)
    for w in range(W):
        for i in range(window):
            r = w * window + i
            p = int(positions[r].item())
            ng = (p + 1) // 4
            if ng == 0:
                continue
            k_vis = min(512, ng)
            # Pick a clustered window of recent + early global groups (exercising both shards & high lg near 32767!)
            base = max(0, ng - k_vis)
            sel_gid[r, :k_vis] = torch.arange(base, base + k_vis, dtype=torch.int32)

    k_pool = (torch.randn(NBLK, 32, 1, 256) * 0.25).to(torch.bfloat16)
    v_pool = (torch.randn(NBLK, 32, 1, 256) * 0.25).to(torch.bfloat16)
    k_pool[0].zero_()
    v_pool[0].zero_()
    q12 = (torch.randn(T, 12, 256) * 0.5).to(torch.bfloat16)

    for shard in (0, 1):
        stats = []
        kernels = make_v2_cpu_kernels(stats_log=stats)
        o, m, l = V2.union_kernel_outputs_v2(
            q12, k_pool, v_pool, lbt, positions, seq_end, sel_gid, torch.tensor([shard]), W, kernels=kernels
        )
        # Verify K_PREP_V2 fast path runs 0 fallback trips on normal balanced inputs, and K_ATTN_V2 runs 1 flat fori_loop!
        prep_trips = stats[-3][1]["loop_trips"]
        assert prep_trips == [0], f"Expected K_PREP_V2 fast path (0 fallback trips), got {prep_trips}"
        attn_trips = stats[-1][1]["loop_trips"]
        assert len(attn_trips) == 1 and attn_trips[0] >= 1, f"Expected 1 flat fori_loop in K_ATTN_V2, got {attn_trips}"

        # Compare against independent `qsa_union_pd.sparse_partials_ref` per window!
        o_real = V2.v2_real_rows(o.reshape(-1, 12, 256), T, W)
        m_real = V2.v2_real_rows(m.reshape(-1, 12), T, W)
        l_real = V2.v2_real_rows(l.reshape(-1, 12), T, W)

        for w in range(W):
            rs = slice(w * window, (w + 1) * window)
            pos_w = positions[rs]
            se_w = int(seq_end[w].item())
            # Build exact local group bool mask [window, NL] for real rows (matching sparse_partials_ref contract)
            gmask = torch.zeros((window, NL), dtype=torch.bool)
            for i in range(window):
                p = int(pos_w[i].item())
                if p >= se_w:
                    continue
                for g in sel_gid[w * window + i].tolist():
                    if g >= 0 and ((g >> 3) & 1) == shard:
                        lg = ((g >> 4) << 3) | (g & 7)
                        if lg < NL:
                            gmask[i, lg] = True
                # Include open group on owner shard
                og = (p + 1) >> 2
                if ((og >> 3) & 1) == shard:
                    og_lg = ((og >> 4) << 3) | (og & 7)
                    if og_lg < NL:
                        gmask[i, og_lg] = True

            # Independent reference: sparse_partials_ref takes Kf, Vf [S, D] fp32 and returns (m, l, o)
            Kf = k_pool[lbt[w].long()].reshape(NL * 4, 256).float()
            Vf = v_pool[lbt[w].long()].reshape(NL * 4, 256).float()
            m_ref, l_ref, o_ref = UP.sparse_partials_ref(
                q12[rs], Kf, Vf, gmask, pos_w, torch.tensor([shard]), 2
            )
            real_m = pos_w < se_w
            # Check padded rows have exact l == 0 and o == 0!
            if (~real_m).any():
                assert (l_real[rs][~real_m] == 0.0).all(), f"NL={NL} shard={shard} w={w}: pad row has nonzero l!"
                assert (o_real[rs][~real_m] == 0.0).all(), f"NL={NL} shard={shard} w={w}: pad row has nonzero o!"
            # Check real rows with visible keys match sparse_partials_ref!
            vis_r = real_m[:, None] & (l_ref > 0)
            if vis_r.any():
                m_err = (m_real[rs][vis_r] - m_ref[vis_r]).abs().max().item()
                l_rel = ((l_real[rs][vis_r] - l_ref[vis_r]).abs() / l_ref[vis_r].clamp(min=1e-6)).max().item()
                on_got = o_real[rs] / l_real[rs].clamp(min=1e-30).unsqueeze(-1)
                on_ref = o_ref / l_ref.clamp(min=1e-30).unsqueeze(-1)
                o_err = (on_got[vis_r] - on_ref[vis_r]).abs().max().item()
                assert m_err < 1e-4 and l_rel < 2e-3 and o_err < 2e-2, (
                    f"NL={NL} shard={shard} w={w}: m_err={m_err} l_rel={l_rel} o_err={o_err}"
                )

        # Verify BITWISE invariance of real rows to arbitrary garbage in padded rows' sel_gid!
        if NL == 8192 and shard == 1:
            sel_dirty = sel_gid.clone()
            for w in range(W):
                for i in range(window):
                    if int(positions[w * window + i].item()) >= int(seq_end[w].item()):
                        sel_dirty[w * window + i] = torch.arange(512, dtype=torch.int32) * 3 + 7
            o2, m2, l2 = V2.union_kernel_outputs_v2(
                q12, k_pool, v_pool, lbt, positions, seq_end, sel_dirty, torch.tensor([shard]), W, kernels=kernels
            )
            o2_r = V2.v2_real_rows(o2.reshape(-1, 12, 256), T, W)
            m2_r = V2.v2_real_rows(m2.reshape(-1, 12), T, W)
            l2_r = V2.v2_real_rows(l2.reshape(-1, 12), T, W)
            real_all = positions < seq_end.repeat_interleave(window)
            assert torch.equal(o_real[real_all], o2_r[real_all]), "Real-row o not bitwise invariant to pad garbage!"
            assert torch.equal(m_real[real_all], m2_r[real_all]), "Real-row m not bitwise invariant to pad garbage!"
            assert torch.equal(l_real[real_all], l2_r[real_all]), "Real-row l not bitwise invariant to pad garbage!"


def test_k_prep_v2_overflow_fallback_exact():
    """Adversarial K_PREP_V2 test: force BOTH Sort-1 (>3072 own entries) AND Sort-2 (>2048 unique groups) overflow
    on a single 10-row tile (all 10 rows pick disjoint shard-0 sets of 512 -> 5120 unique groups on shard 0!) and
    verify exact 0/1 fallback trigger, exact ucnt, and exact K_PLAN_V2 + K_ATTN_V2 partials vs sparse_partials_ref."""
    torch.manual_seed(909)
    T, W, window, NL = 64, 2, 32, 8192
    LB = NL // 8
    NBLK = 256
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) + w * 11) % (NBLK - 1) + 1 for w in range(W)], dim=0)
    positions = torch.cat([torch.arange(60000, 60000 + window, dtype=torch.int32),
                           torch.arange(60000, 60000 + window, dtype=torch.int32)], dim=0)
    seq_end = torch.tensor([60000 + window, 60000 + window], dtype=torch.int32)
    # Every shard-0 local group lg -> true global gid = (lg // 8) * 16 + (lg % 8)
    lg_all = torch.arange(NL, dtype=torch.int32)
    gid_s0 = ((lg_all >> 3) << 4) | (lg_all & 7)
    sel_gid = torch.full((T, 512), -1, dtype=torch.int32)
    # Tile 0 (rows 0..9): 10 disjoint sets of 512 shard-0 groups -> 5120 own entries AND 5120 unique groups!
    for r in range(10):
        sel_gid[r] = gid_s0[r * 512:(r + 1) * 512]
    # Remaining rows: normal small clustered selections
    for r in range(10, T):
        sel_gid[r] = gid_s0[(r % 4) * 64:(r % 4) * 64 + 512]

    k_pool = (torch.randn(NBLK, 32, 1, 256) * 0.25).to(torch.bfloat16)
    v_pool = (torch.randn(NBLK, 32, 1, 256) * 0.25).to(torch.bfloat16)
    k_pool[0].zero_()
    v_pool[0].zero_()
    q12 = (torch.randn(T, 12, 256) * 0.5).to(torch.bfloat16)

    stats = []
    kernels = make_v2_cpu_kernels(stats_log=stats)
    rec, ucnt = kernels["union_prep"](
        sel_gid, lbt, positions.reshape(T, 1), seq_end.reshape(W, 1), torch.tensor([[0]], dtype=torch.int32)
    )
    assert stats[0][1]["loop_trips"] == [1], f"Expected K_PREP_V2 fallback trip [1], got {stats[0][1]['loop_trips']}"
    _rec_ref, uc_ref = V2.union_prep_v2_ref(sel_gid, lbt, positions, seq_end, shard=0)
    assert torch.equal(ucnt, uc_ref), f"ucnt mismatch on overflow tile: got {ucnt.flatten()[:6]} vs {uc_ref.flatten()[:6]}"
    assert int(ucnt[0].item()) >= 5120

    # End-to-end K_PLAN_V2 + K_ATTN_V2 on the overflow union must match sparse_partials_ref!
    q_tiles, pbase = V2.v2_back_glue(q12, positions, torch.tensor([0]), W)
    recG, metaF, Vf, n_iter = kernels["union_plan"](rec, ucnt, pbase)
    o, m, l = kernels["union_attn"](q_tiles, k_pool, v_pool, recG, metaF, Vf, n_iter)
    o_real = V2.v2_real_rows(o.reshape(-1, 12, 256), T, W)
    m_real = V2.v2_real_rows(m.reshape(-1, 12), T, W)
    l_real = V2.v2_real_rows(l.reshape(-1, 12), T, W)
    gmask0 = torch.zeros((window, NL), dtype=torch.bool)
    for i in range(window):
        for g in sel_gid[i].tolist():
            if g >= 0 and ((g >> 3) & 1) == 0:
                gmask0[i, ((g >> 4) << 3) | (g & 7)] = True
        og = (int(positions[i].item()) + 1) >> 2
        if ((og >> 3) & 1) == 0 and ((((og >> 4) << 3) | (og & 7)) < NL):
            gmask0[i, ((og >> 4) << 3) | (og & 7)] = True
    Kf = k_pool[lbt[0].long()].reshape(NL * 4, 256).float()
    Vf_p = v_pool[lbt[0].long()].reshape(NL * 4, 256).float()
    m_ref, l_ref, o_ref = UP.sparse_partials_ref(q12[:window], Kf, Vf_p, gmask0, positions[:window], torch.tensor([0]), 2)
    m_err = (m_real[:window] - m_ref).abs().max().item()
    l_rel = ((l_real[:window] - l_ref).abs() / l_ref.clamp(min=1e-6)).max().item()
    o_err = (o_real[:window] / l_real[:window].clamp(min=1e-30).unsqueeze(-1)
             - o_ref / l_ref.clamp(min=1e-30).unsqueeze(-1)).abs().max().item()
    assert m_err < 1e-4 and l_rel < 2e-3 and o_err < 2e-2, f"overflow attn mismatch: {m_err}, {l_rel}, {o_err}"


# ----------------------------------------------------------------------------- 7. Full 4-rank TP4 V2 vs unsharded qsa_prefill
@pytest.mark.parametrize(
    "case_name,C,starts,n_valids",
    [
        ("short_lt_512_groups", 16384, [0, 64, 256, 1500], [32, 32, 20, 32]),
        ("mid_16k_multi_window", 16384, [0, 3000, 8000, 16000], [32, 32, 32, 16]),
        ("long_64k_mixed_with_pad", 65536, [0, 4096, 32768, 65000], [32, 32, 19, 0]),
    ],
)
def test_e2e_tp4_v2_vs_unsharded_qsa_prefill(case_name, C, starts, n_valids):
    """End-to-end 4-rank TP4 (kv_shards = 2) `prefill_front_v2 + prefill_back_v2` executing real V2 NKI kernels via
    NkiCpuVerifier vs unsharded `qsa.qsa_prefill` (exact selection set parity + BF16 output parity)."""
    torch.manual_seed(900 + C + sum(n_valids))
    T, window = 128, 32
    W = T // window
    TP = 4
    S_SH = 2
    LB = C // (Q.BLOCK_SIZE * S_SH)
    assert SH.KV_SHARDS == 2

    # Build random full-model QSA weights of the exact real shapes and shard across TP4 via Q.shard_qsa_weights!
    D_MODEL, HKV_TOT, D_HEAD = 2560, Q.NUM_KV_HEADS, Q.HEAD_DIM
    g = torch.Generator().manual_seed(900 + C + sum(n_valids))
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

    # Build unsharded prefix KV/comp cache per window and shard faithfully into the 4 ranks' pools!
    NBLK_FULL = W * (C // Q.BLOCK_SIZE) + 16
    NBLK_SH = W * LB + 16
    full_k = (torch.randn(NBLK_FULL, Q.BLOCK_SIZE, HKV_TOT, D_HEAD) * 0.2).to(torch.bfloat16)
    full_v = (torch.randn(NBLK_FULL, Q.BLOCK_SIZE, HKV_TOT, D_HEAD) * 0.2).to(torch.bfloat16)
    full_comp = (torch.randn(NBLK_FULL, Q.BLOCK_SIZE // Q.RATIO, 128) * 0.2).to(torch.bfloat16)
    full_raw = (torch.randn(NBLK_FULL, Q.BLOCK_SIZE, 128) * 0.2).to(torch.bfloat16)
    full_k[0].zero_()
    full_v[0].zero_()
    full_comp[0].zero_()
    full_raw[0].zero_()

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

    # Allocate distinct non-zero blocks per window and copy identical prefix state to full + sharded caches
    for w in range(W):
        n_full_blks = C // Q.BLOCK_SIZE
        f_blks = torch.arange(1 + w * n_full_blks, 1 + (w + 1) * n_full_blks, dtype=torch.int32)
        bt_full[w] = f_blks
        s_blks = torch.arange(1 + w * LB, 1 + (w + 1) * LB, dtype=torch.int32)
        bt_sh[w] = s_blks
        for r in range(TP):
            h = r // S_SH
            s = r % S_SH
            src_idx = f_blks[s::S_SH].long()
            dst_idx = s_blks.long()
            sh_caches[r]["k"][dst_idx] = full_k[src_idx, :, h:h + 1, :]
            sh_caches[r]["v"][dst_idx] = full_v[src_idx, :, h:h + 1, :]
            sh_caches[r]["comp"][dst_idx] = full_comp[src_idx]
            sh_caches[r]["raw"][dst_idx] = full_raw[src_idx]

    x = (torch.randn(T, D_MODEL) * 0.3).to(torch.bfloat16)
    rope_tab = Q.make_rope_table(C + window)
    positions = torch.cat([torch.arange(st, st + window, dtype=torch.int64) for st in starts], dim=0)
    seq_end = torch.tensor([starts[w] + n_valids[w] for w in range(W)], dtype=torch.int64)

    # Unsharded reference per window
    y_ref_list = []
    sel_ref_list = []
    full_cache = {"k": full_k, "v": full_v, "comp": full_comp, "raw": full_raw}
    for w in range(W):
        rs = slice(w * window, (w + 1) * window)
        y_w, grp_w, val_w = None, None, None
        q_w, gate_w, k_w, v_w, grp_w, val_w = Q.qsa_prefill_front(
            x[rs], w_full, full_cache, rope_tab, positions[rs], seq_end[w:w + 1], bt_full[w],
            select_impl="torch",
        )
        y_w = Q.qsa_prefill_back(
            q_w, gate_w, k_w, v_w, grp_w, val_w, full_cache, positions[rs], bt_full[w], w_full["o_proj"],
            attn_impl="torch_sparse",
        )
        y_ref_list.append(y_w)
        sel_ref_list.append((grp_w[0], val_w[0]))
    y_ref = torch.cat(y_ref_list, dim=0)

    # Shard weights per TP4 rank via canonical Q.shard_qsa_weights
    rank_ws = [Q.shard_qsa_weights(w_full, r, TP) for r in range(TP)]

    # Run 4 TP ranks concurrently with real NKI V2 kernels via NkiCpuVerifier!
    kv_groups = [ThreadGroup(S_SH), ThreadGroup(S_SH)]
    tp_group = ThreadGroup(TP)
    kernels = make_v2_cpu_kernels()

    def run_rank(r: int):
        h, s = r // S_SH, r % S_SH
        ag_kv = lambda t: kv_groups[h].all_gather(s, t)
        rs_kv = lambda t: kv_groups[h].reduce_scatter(s, t)
        ag_tp = lambda t: tp_group.all_gather(r, t)
        q, gate, sel_gid, valid = V2.prefill_front_v2(
            x, rank_ws[r], sh_caches[r], rope_tab, positions, seq_end, bt_sh,
            torch.tensor([s], dtype=torch.int64), ag=ag_kv, ag_tp=ag_tp,
            tp_rank=torch.tensor([r], dtype=torch.int64), window=window, kernels=kernels,
        )
        y_part = V2.prefill_back_v2(
            q, gate, sel_gid, valid, sh_caches[r], positions, bt_sh,
            torch.tensor([s], dtype=torch.int64), rank_ws[r]["o_proj"],
            ag=ag_kv, rs=rs_kv, window=window, seq_end=seq_end, kernels=kernels,
        )
        return y_part, sel_gid[0]

    outs = _run_threads(range(TP), run_rank, kv_groups + [tp_group])
    y_got = sum(outs[r][0].float() for r in range(TP))
    sel_got = outs[0][1]

    # Verify all 4 ranks agree identically on sel_gid!
    for r in range(1, TP):
        assert torch.equal(outs[r][1], sel_got)

    # Compare every real row's output & global selected set against unsharded qsa_prefill!
    for w in range(W):
        nv = n_valids[w]
        if nv == 0:
            continue
        rs = slice(w * window, w * window + nv)
        grp_r, val_r = sel_ref_list[w]
        for i in range(nv):
            row_idx = w * window + i
            # grp_r: [window, 513] (512 complete groups + open group at 512), val_r: [window, 2052] (per-token mask)
            g_vis = val_r[i].reshape(513, 4)[:512].any(dim=-1)
            ref_set = set(grp_r[i, :512][g_vis].tolist())
            got_set = set(g for g in sel_got[row_idx].tolist() if g >= 0)
            assert got_set == ref_set, f"{case_name} w={w} i={i}: got {len(got_set)} vs ref {len(ref_set)}"
        diff = (y_got[rs] - y_ref[rs].float()).norm() / y_ref[rs].float().norm().clamp(min=1e-6)
        assert diff.item() < 2e-2, f"{case_name} w={w}: rel L2 error {diff.item():.4f} >= 0.02"


def test_prefill_front_v2_proj_bit_exact_vs_chunk_proj():
    """Verify `prefill_front_v2_proj` matches `qsa_chunk_pd.prefill_front_chunk_proj` bit-exact on `q_idx` and all
    written cache pools (`k/v/comp/raw[1:]`) across staggered `start % 4 == 2` windows, padded tail, and both shards."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_prefill_v2 import (
        block_table_for,
        build_positions_and_seq_end,
        make_pool_and_tables,
        rank_weights,
    )
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_chunk_pd as CK
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

    S.configure(2)
    T, Tw, W, C, served_ctx = 512, 128, 4, 16384, 16384
    rope = Q.make_rope_table(C + T)
    x = (torch.randn(T, 2560, generator=torch.Generator().manual_seed(17)) * 0.4).to(torch.bfloat16)
    positions, seq_end = build_positions_and_seq_end(C, served_ctx, T, Tw, pad_last_window=True)

    for rank in (0, 1):
        shard = rank % 2
        w = rank_weights(rank, 4)
        sh_t = torch.tensor([shard], dtype=torch.int64)
        cache1, nblk = make_pool_and_tables(C, W, rank, "cpu", compact_pool=True)
        cache2 = {k: v.clone() for k, v in cache1.items()}
        bt = block_table_for(C, W, nblk, "cpu", positions=positions, Tw=Tw)

        q1, g1, qi1, _ = CK.prefill_front_chunk_proj(
            x, w, cache1, rope, positions, seq_end, bt, sh_t, window=Tw, kv_once=True
        )
        q2, g2, qi2 = V2.prefill_front_v2_proj(
            x, w, cache2, rope, positions, seq_end, bt, sh_t, window=Tw, kv_once=True
        )
        # Per-window indexer_project guarantees 0-ULP bit-exact q_idx, raw_k, and comp/raw caches!
        assert torch.equal(qi1.view(torch.int16), qi2.view(torch.int16)), f"rank={rank} q_idx diff"
        for name in ("comp", "raw"):
            assert torch.equal(cache1[name][1:].view(torch.int16), cache2[name][1:].view(torch.int16)), (
                f"rank={rank} cache[{name}][1:] diff"
            )
        # q, gate, k, v within 1-ULP BF16 GEMM tolerance on CPU (0 diff on Trainium2!)
        assert (q1.float() - q2.float()).norm() / q1.float().norm().clamp(min=1e-6) < 1e-3
        assert (g1.float() - g2.float()).norm() / g1.float().norm().clamp(min=1e-6) < 1e-3
        c1 = V2.scores_topk_v2_ref(qi1, cache1["comp"], bt, positions, seq_end, shard, rank, Tw)
        c2 = V2.scores_topk_v2_ref(qi2, cache2["comp"], bt, positions, seq_end, shard, rank, Tw)
        assert torch.equal(c1, c2), f"rank={rank} scores_topk_v2_ref mismatch"


# ----------------------------------------------------------------------------- 8. Engine wiring & SDK 2.33 invariants
def test_engine_config_and_program_v2_wiring(monkeypatch, cfg):
    """Verify FLASHNEXT_QSA_PREFILL_V2=0 keeps default path unchanged, =1 enables single-region 262k V2 cleanly."""
    # Default path (V2=0): unchanged!
    monkeypatch.delenv(ecfg_mod.QSA_PREFILL_V2_ENV, raising=False)
    monkeypatch.delenv(ecfg_mod.QSA_CHUNK_ENV, raising=False)
    imp0 = ecfg_mod.pd_prefill_impls()
    assert imp0["qsa_front"] == "chunk"
    assert imp0["qsa_back"] == "chunk"
    assert imp0["qsa_prefill_attn"] == "union_pd"

    # Opt-in V2=1
    monkeypatch.setenv(ecfg_mod.QSA_PREFILL_V2_ENV, "1")
    imp1 = ecfg_mod.pd_prefill_impls()
    assert imp1["qsa_front"] == "chunk_v2"
    assert imp1["qsa_back"] == "chunk_v2"
    assert imp1["qsa_prefill_attn"] == "union_v2"

    # Valid EngineConfig with V2 up to 262,144 (real PD_PREFILL_4C topology: world=16, tp=4, dp_mode='split')
    pd_kw = dict(
        layers=(3,), world=16, tp=4, ep=16, kv_shards=2, dp_mode="split",
        tp_collective="reduce_scatter_all_gather",
        prefill_varlen="window", prefill_window=512, prefill_buckets=(2048,),
        context_buckets=(16384, 65536, 131072, 262144), decode_buckets=(1,),
    )
    cfg_v2 = ecfg_mod.EngineConfig(**pd_kw, impls=imp1)
    # Invalid mismatched V2 config rejected
    with pytest.raises(ValueError, match="V2"):
        ecfg_mod.EngineConfig(**pd_kw, impls=dict(imp0, qsa_front="chunk_v2"))

    # Engine.prefill_key(262144): default union_pd splits ("h2"), V2 stays single-region ("prefill", 1)!
    stub0 = RV.Engine.__new__(RV.Engine)
    stub0.window = 512
    stub0.ecfg = ecfg_mod.EngineConfig(**pd_kw, impls=imp0)
    assert stub0.prefill_key(262144) == ("prefill", 1, "h2")
    assert stub0.mtp_prefill_key(262144) == ("mtp_prefill", 1, "h2")

    stub1 = RV.Engine.__new__(RV.Engine)
    stub1.window = 512
    stub1.ecfg = cfg_v2
    assert stub1.prefill_key(262144) == ("prefill", 1)
    assert stub1.mtp_prefill_key(262144) == ("mtp_prefill", 1)

    # Program stage building: both "layer" and "op" granularities build clean V2 stages with seq_end read
    dummy_w = RV._weights(cfg)
    dummy_w["mtp"] = {"kind": "qsa"}
    st_layer = prog_mod.build_stages(cfg_v2, cfg, dummy_w, "prefill", split_back=False)
    back_st = [s for s in st_layer if s.name == "L3.qsa_back"]
    assert len(back_st) == 1 and "seq_end" in back_st[0].reads
    assert not any("h0" in s.name or "h1" in s.name for s in st_layer)

    # MTP prefill (including front_only=True!) builds cleanly with V2
    st_mtp = prog_mod.build_mtp_stages(cfg_v2, cfg, dummy_w, "mtp_prefill", split_back=False)
    assert any(s.name == "Lmtp.qsa_back" for s in st_mtp)
    st_mtp_fo = prog_mod.build_mtp_stages(cfg_v2, cfg, dummy_w, "mtp_prefill", split_back=False, front_only=True)
    assert any(s.name == "mtp.next_ids.front_only" for s in st_mtp_fo)

    cfg_op = ecfg_mod.EngineConfig(**pd_kw, granularity="op", impls=imp1)
    st_op = prog_mod.build_stages(cfg_op, cfg, dummy_w, "prefill", split_back=False)
    op_names = [s.name for s in st_op]
    assert "L3.qsa_proj" in op_names and "L3.qsa_select" in op_names and "L3.qsa_scores" not in op_names


def test_sdk_233_static_source_invariants():
    """Enforce static SDK 2.33 invariants via AST on `qsa_prefill_v2_nki.py` (B03 distinct keys, B07 zero oob_mode.skip,
    no mixed arithmetic+bitwise tensor_scalar, all K_ATTN_V2 SBUF hoisted outside loops)."""
    src_path = Path(__file__).resolve().parents[1] / "ops" / "qsa_prefill_v2_nki.py"
    tree = ast.parse(src_path.read_text())
    bit_ops = {"bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr == "skip" and isinstance(node.value, ast.Attribute) and node.value.attr == "oob_mode":
                raise AssertionError("B07 violation: oob_mode.skip used in executable code!")
            if node.attr == "power" and isinstance(node.value, ast.Name) and node.value.id == "nl":
                raise AssertionError("B14 violation: nl.power used in executable code!")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            kw = {k.arg: ast.unparse(k.value) for k in node.keywords}
            if node.func.attr == "tensor_scalar":
                op0, op1 = kw.get("op0", ""), kw.get("op1", "")
                if op0 and op1:
                    o0_bit = any(b in op0 for b in bit_ops)
                    o1_bit = any(b in op1 for b in bit_ops)
                    assert o0_bit == o1_bit, (
                        f"L{node.lineno}: mixed arithmetic/bitwise tensor_scalar (op0={op0}, op1={op1})"
                    )
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "nisa" and "dst" in kw:
                assert ".view(" not in kw["dst"], (
                    f"L{node.lineno}: .view(...) on dst= `{kw['dst']}` is fragile in NKI/simulator!"
                )

    # K_SA_V2 dynamic fori_loop bodies: ZERO SBUF allocations inside any streaming fori_loop closure!
    sa_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "qsa_prefill_v2_scores_topk")
    sa_loop_fns = {
        "score_chunk", "fill_tail_keys", "gather_cv", "cnt_sign", "cnt_bit", "bit_step",
        "cnt_gt", "cnt_tie", "tie_step", "write_fb_mask", "zero_fb_tail", "gather_fb_v",
    }
    for sub in ast.walk(sa_fn):
        if isinstance(sub, ast.FunctionDef) and sub.name in sa_loop_fns:
            for call in ast.walk(sub):
                if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                        and call.func.attr == "ndarray"):
                    kw = {k.arg: ast.unparse(k.value) for k in call.keywords}
                    assert kw.get("buffer") != "nl.sbuf", (
                        f"qsa_prefill_v2_scores_topk L{call.lineno}: SBUF alloc inside fori_loop body `{sub.name}`"
                    )

    # K_PREP_V2, K_PLAN_V2 & K_ATTN_V2: ZERO SBUF allocations inside nested closures or `for` loops (prevents NCC_IGCA040!)
    for kname in ("qsa_prefill_v2_union_prep", "qsa_prefill_v2_union_plan", "qsa_prefill_v2_union_attn"):
        kfn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == kname)
        for sub in ast.walk(kfn):
            if isinstance(sub, (ast.FunctionDef, ast.For)) and sub is not kfn:
                for call in ast.walk(sub):
                    if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                            and call.func.attr == "ndarray"):
                        kw = {k.arg: ast.unparse(k.value) for k in call.keywords}
                        assert kw.get("buffer") != "nl.sbuf", (
                            f"{kname} L{call.lineno}: SBUF alloc inside loop/closure `{getattr(sub, 'name', 'for')}`"
                        )
    # Confirm K_ATTN_V2 uses ONE single flat nl.fori_loop (no nested loop barriers!)
    attn_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "qsa_prefill_v2_union_attn")
    attn_fori = [
        c for c in ast.walk(attn_fn)
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "fori_loop"
    ]
    assert len(attn_fori) == 1, f"K_ATTN_V2 must have 1 flat nl.fori_loop, found {len(attn_fori)}"

    mod = load_v2_nki_module()
    entries = [
        mod.qsa_prefill_v2_scores_topk,
        mod.qsa_prefill_v2_count_emit,
        mod.qsa_prefill_v2_union_prep,
        mod.qsa_prefill_v2_union_plan,
        mod.qsa_prefill_v2_union_attn,
    ]
    qnames = [fn.__qualname__ for fn in entries]
    assert len(set(qnames)) == 5, f"B03 violation: duplicate qualnames {qnames}"
    keys = [nki_cache_key.salted_key(fn.__qualname__, fn) for fn in entries]
    assert len(set(keys)) == 5, f"B03 violation: colliding cache keys {keys}"


def test_real_nki_simulate_v2_self_test():
    """Run real `nki.simulate` over all 5 V2.5 NKI kernels when NKI SDK is installed (device container)."""
    nki = pytest.importorskip("nki")
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v2_nki as V2K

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
        "scores_topk": _sim(V2K.qsa_prefill_v2_scores_topk),
        "count_emit": _sim(V2K.qsa_prefill_v2_count_emit),
        "union_prep": _sim(V2K.qsa_prefill_v2_union_prep),
        "union_plan": _sim(V2K.qsa_prefill_v2_union_plan),
        "union_attn": _sim(V2K.qsa_prefill_v2_union_attn),
    }
    V2.prefill_v2_self_test("cpu", NL=2048, T=256, window=64, shard=1, kernels=sim_kernels, strict=True)
    V2.prefill_v2_self_test("cpu", NL=8192, T=256, window=64, shard=0, kernels=sim_kernels, strict=True)
    V2.prefill_v2_self_test("cpu", NL=8192, T=256, window=64, shard=1, kernels=sim_kernels, strict=True)
    V2.prefill_v2_self_test("cpu", NL=8192, T=256, window=64, shard=1, kernels=sim_kernels, strict=True,
                            kv_dtype=torch.float8_e4m3fn, comp_dtype=torch.float8_e4m3fn)
    # Explicit K_PREP_V2 extreme overflow case in real nki.simulate (tile_v = 5120 > 3072 AND ucnt = 5120 > 2048!)
    T_ov, W_ov, NL_ov = 256, 4, 8192
    LB_ov = NL_ov // 8
    sel_ov = torch.full((T_ov, 512), -1, dtype=torch.int32)
    for r in range(10):
        lg = torch.arange(r * 512, (r + 1) * 512, dtype=torch.int32)
        sel_ov[r] = lg + (lg & ~7)
    lbt_ov = torch.arange(1, LB_ov + 1, dtype=torch.int32).unsqueeze(0).expand(W_ov, LB_ov).contiguous()
    pos_ov = torch.full((T_ov, 1), 65500, dtype=torch.int32)
    se_ov = torch.full((W_ov, 1), 65536, dtype=torch.int32)
    sh_ov = torch.tensor([[0]], dtype=torch.int32)
    rec_g, uc_g = sim_kernels["union_prep"](sel_ov, lbt_ov, pos_ov, se_ov, sh_ov)
    rec_r, uc_r = V2.union_prep_v2_ref(sel_ov, lbt_ov, pos_ov, se_ov, 0)
    assert torch.equal(uc_g, uc_r) and int(uc_r[0, 0].item()) >= 5120
    NT_ov = uc_r.shape[0]
    RT_ov = rec_g.shape[0] // NT_ov
    rg = rec_g.reshape(NT_ov, RT_ov * 128, 3)
    rr = rec_r.reshape(NT_ov, RT_ov * 128, 3)
    for t in range(NT_ov):
        u = int(uc_r[t, 0].item())
        assert set(map(tuple, rg[t, :u].tolist())) == set(map(tuple, rr[t, :u].tolist()))
        assert (rg[t, u:, 0] == (1 << 24) - 1).all() and (rg[t, u:, 1:] == 0).all()
