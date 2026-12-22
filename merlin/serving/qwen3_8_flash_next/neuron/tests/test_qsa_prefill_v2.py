"""CPU verification suite for the Clean-Slate V2 QSA prefill kernels (`qsa_prefill_v2_nki.py`, `qsa_prefill_v2.py`).

Executes the NKI kernels in `qsa_prefill_v2_nki.py` across LNC2 programs (`pid = 0, 1`) via `_nki_cpu_verifier`
(and real `nki.simulate` when `nki` is installed), enforcing SDK 2.33 invariants (B01, B02, B03, B07, B08, B14) and
verifying exact numerical parity against pure-PyTorch oracles and `qsa_union_pd.sparse_partials_ref` across:
  1. Bijective bf16 key codec over all 32,768 local group IDs + invalid sentinel.
  2. Short-context (`nvl <= 512`) zero-fallback fast path (`nvl in {0, 1, 7, 17, 511, 512, 513}`).
  3. Context-true dynamic `n_chunks` scaling up to C = 262,144 (`NL = 32,768`): 16k -> 1 chunk, 82k -> 4 chunks,
     262k -> 11 chunks, plus padded-tail non-inflation.
  4. Adversarial ties: in-candidate exact fp32 ties (0 fallback) and >512-way bf16-high-bit ties (exact synced
     dynamic fallback in both single-shot and streaming modes).
  5. `K_B2_EMIT_V2` exact global top-512 counting & `-1` padding for `< 512` visible groups and cross-shard ties.
  6. Single-pass `K_PREP_V2 + K_ATTN_V2` up to C = 262,144 (`NL = 32,768`) vs `qsa_union_pd.sparse_partials_ref`,
     multi-window packed requests, padded tail bitwise invariance, and 0-trip all-pad tile pairs.
  7. SDK 2.33 static source invariants, and K_PREP_V2's overflow fallback under real `nki.simulate`.

The served composition (the V2.7 front and back: `qsa_prefill_v27.py`) is tested end to end in
`test_qsa_prefill_v27.py`.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron import nki_cache_key
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v2 as V2
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP
from merlin.serving.qwen3_8_flash_next.neuron.tests._nki_cpu_verifier import (
    load_v2_nki_module,
    make_v2_cpu_kernels,
)

# Keep CPU OpenMP contention bounded on multi-core hosts (never raise above OMP_NUM_THREADS=1)
if torch.get_num_threads() > 2:
    torch.set_num_threads(2)


@pytest.fixture(autouse=True)
def _ks2_layout():
    """Run all V2 tests under PD_PREFILL_4C's kv_shards = 2 layout and restore on teardown."""
    prev = SH.KV_SHARDS
    SH.configure(2)
    try:
        yield
    finally:
        SH.configure(prev)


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
        # Verify K_PREP_V2 rev 7 runs W // 2 window-loop trips + 0 fallback trips on normal inputs, and K_ATTN_V2 runs 1 flat fori_loop!
        prep_trips = stats[-3][1]["loop_trips"]
        assert prep_trips == [W // 2, 0], f"Expected K_PREP_V2 rev 7 fast path [{W // 2}, 0], got {prep_trips}"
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
    """Adversarial K_PREP_V2 test: force BOTH Sort-1 (>4096 own entries) AND Sort-2 (>3072 unique groups) overflow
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
    assert stats[0][1]["loop_trips"] == [W // 2, 1, W // 2, 1, 1], (
        f"Expected K_PREP_V2 rev 8 overflow trips [{W // 2}, 1, {W // 2}, 1, 1], got {stats[0][1]['loop_trips']}"
    )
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


def _assert_prep_records_exact(rec_got: torch.Tensor, uc_got: torch.Tensor, rec_ref: torch.Tensor, uc_ref: torch.Tensor,
                               k2_fast: int = 2048):
    assert torch.equal(uc_got, uc_ref), f"ucnt mismatch: {uc_got.flatten().tolist()} vs {uc_ref.flatten().tolist()}"
    nt = uc_ref.shape[0]
    rt = rec_got.shape[0] // nt
    rg = rec_got.reshape(nt, rt * 128, 3)
    rr = rec_ref.reshape(nt, rt * 128, 3)
    padrow = (1 << 24) - 1
    for t in range(nt):
        u = int(uc_ref[t, 0].item())
        assert set(map(tuple, rg[t, :u].tolist())) == set(map(tuple, rr[t, :u].tolist())), f"tile {t} record mismatch"
        trip_end = max((u + 255) // 256, 1) * 256
        assert (rg[t, u:trip_end, 0] == padrow).all() and (rg[t, u:trip_end, 1:] == 0).all(), f"tile {t} pad mismatch"
        assert trip_end <= (rt * 128 if u > k2_fast else k2_fast)
    # Pre-initialized K_PLAN_V2 `lastpad` rows (RT - 2 .. RT - 1) on the final 2 tiles must stay intact.
    for t in (nt - 2, nt - 1):
        lp0 = (rt - 2) * 128
        assert (rg[t, lp0:, 0] == padrow).all() and (rg[t, lp0:, 1:] == 0).all(), f"tile {t} lastpad mismatch"


def test_k_prep_v2_per_group_fallback_selective():
    """Verify K_PREP_V2 rev 8 raised headroom (K1=4096, K2=3072) and selective LNC2-synced per-(window, group)
    fallback on T=512, W=4, window=128 (NTw_p=13, n_grp=2, nw_p=2): clean windows skip lbt load and clean groups
    skip full_b re-run."""
    T, W, window, NL = 512, 4, 128, 8192
    LB, NBLK = NL // 8, 256
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) * 3 + w * 11) % (NBLK - 1) + 1 for w in range(W)], dim=0)
    positions = torch.cat([torch.arange(60000, 60000 + window, dtype=torch.int32) for _ in range(W)], dim=0)
    seq_end = torch.full((W,), 60000 + window, dtype=torch.int32)
    lg_all = torch.arange(NL, dtype=torch.int32)
    gid_s0 = ((lg_all >> 3) << 4) | (lg_all & 7)
    gid_s1 = gid_s0 | 8

    sel_base = torch.full((T, 512), -1, dtype=torch.int32)
    for r in range(T):
        off = (r % 4) * 32
        sel_base[r, :128] = gid_s0[off:off + 128]
    sh0 = torch.tensor([[0]], dtype=torch.int32)

    # 1. Between old K1 (3072) and new (4096) with u10 <= K2 (2048): tile_v=3840, u10~1824 -> ZERO fallback!
    sel_hi = sel_base.clone()
    for r in range(10):
        sel_hi[r, :384] = gid_s0[r * 160:r * 160 + 384]
        sel_hi[r, 384:] = gid_s1[:128]
    stats_hi = []
    rec_hi, uc_hi = make_v2_cpu_kernels(stats_log=stats_hi)["union_prep"](
        sel_hi, lbt, positions.view(T, 1), seq_end.view(W, 1), sh0
    )
    assert stats_hi[0][1]["loop_trips"] == [2, 0], f"Unexpected fallback inside raised fast path: {stats_hi[0][1]['loop_trips']}"
    rec_hi_r, uc_hi_r = V2.union_prep_v2_ref(sel_hi, lbt, positions, seq_end, shard=0)
    assert 1536 < int(uc_hi_r[0, 0].item()) <= 2048
    _assert_prep_records_exact(rec_hi, uc_hi, rec_hi_r, uc_hi_r)

    # 2. Pure Sort-1 overflow (>4096 own entries, u10<=520) on pid=1, w_cnt=0, g_idx=1 (win 1, rows 80..89).
    sel_s1 = sel_base.clone()
    for r in range(10):
        sel_s1[window + 80 + r] = gid_s0[:512]
    stats_s1 = []
    rec_s1, uc_s1 = make_v2_cpu_kernels(stats_log=stats_s1)["union_prep"](
        sel_s1, lbt, positions.view(T, 1), seq_end.view(W, 1), sh0
    )
    assert stats_s1[0][1]["loop_trips"] == [2, 1, 2, 1, 0, 1, 0, 0, 0], (
        f"Expected only (w_cnt=0, g_idx=1) redo, got {stats_s1[0][1]['loop_trips']}"
    )
    rec_s1_r, uc_s1_r = V2.union_prep_v2_ref(sel_s1, lbt, positions, seq_end, shard=0)
    assert int(uc_s1_r[13 + 8, 0].item()) <= 520
    _assert_prep_records_exact(rec_s1, uc_s1, rec_s1_r, uc_s1_r)

    # 3. Pure Sort-2 overflow (tile_v<=3610 <= 4096, u10>=3600 > 3072) on pid=0, w_cnt=1, g_idx=0 (win 2, rows 0..9).
    sel_s2 = sel_base.clone()
    for r in range(10):
        sel_s2[2 * window + r, :360] = gid_s0[r * 360:(r + 1) * 360]
        sel_s2[2 * window + r, 360:] = gid_s1[:152]
    stats_s2 = []
    rec_s2, uc_s2 = make_v2_cpu_kernels(stats_log=stats_s2)["union_prep"](
        sel_s2, lbt, positions.view(T, 1), seq_end.view(W, 1), sh0
    )
    assert stats_s2[0][1]["loop_trips"] == [2, 1, 2, 0, 0, 0, 1, 1, 0], (
        f"Expected only (w_cnt=1, g_idx=0) redo, got {stats_s2[0][1]['loop_trips']}"
    )
    rec_s2_r, uc_s2_r = V2.union_prep_v2_ref(sel_s2, lbt, positions, seq_end, shard=0)
    assert int(uc_s2_r[2 * 13, 0].item()) >= 3600
    _assert_prep_records_exact(rec_s2, uc_s2, rec_s2_r, uc_s2_r)


def test_k_attn_v2_fp8_te_id_bit_exact_vs_bf16():
    """Verify K_ATTN_V2 rev 7 zero-cast FP8 `te_id` + `rd_q=scalar` matches the untouched BF16 path bit-for-bit
    on exact-widened FP8 pools (including multi-trip tiles so all s/dt/u `vec`/`act` evicts fire, plus extreme
    finite FP8 values +/-240 and subnormal -2^-9), and replaces 16 `nc_transpose`s/trip with 16 `nc_matmul`s/trip."""
    torch.manual_seed(977)
    T, W, window, NL = 128, 4, 32, 2048
    LB, NBLK = NL // 8, 64
    starts = [0, 3000, 12000, 8000]
    positions = torch.cat([torch.arange(st, st + window, dtype=torch.int32) for st in starts], dim=0)
    seq_end = torch.tensor([window, 3000 + window, 12000 + window, 8000 + 17], dtype=torch.int32)
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) * 3 + w * 7) % (NBLK - 1) + 1 for w in range(W)], dim=0)

    lg_all = torch.arange(NL, dtype=torch.int32)
    gid_s1 = ((lg_all >> 3) << 4) | 8 | (lg_all & 7)
    sel_gid = torch.full((T, 512), -1, dtype=torch.int32)
    for w in range(W):
        for i in range(window):
            r = w * window + i
            if w in (1, 2):
                # 10 rows per tile span ~520 unique shard-1 groups -> 3 trips/tile across both LNC2 cores
                off = ((i % 10) * 44) % 900
                sel_gid[r, :128] = gid_s1[off:off + 128]
            else:
                ng = (int(positions[r].item()) + 1) // 4
                kv = min(256, ng)
                if kv > 0:
                    sel_gid[r, :kv] = torch.arange(ng - kv, ng, dtype=torch.int32)

    k_fp8 = Q.to_pool_dtype((torch.randn(NBLK, 32, 1, 256) * 0.5).to(torch.bfloat16), torch.float8_e4m3fn)
    v_fp8 = Q.to_pool_dtype((torch.randn(NBLK, 32, 1, 256) * 0.5).to(torch.bfloat16), torch.float8_e4m3fn)
    k_fp8[0].zero_()
    v_fp8[0].zero_()
    # Inject extreme finite FP8 E4M3 values (+/-240.0, +/-subnormal 2^-9) to verify zero precision/range loss in te_id
    extremes = torch.tensor([-240.0, -2.0 ** -9, 0.0, 2.0 ** -9, 240.0], dtype=torch.float32).to(torch.float8_e4m3fn)
    k_fp8[1, 0, 0, :5] = extremes
    k_bf16 = k_fp8.to(torch.bfloat16).contiguous()
    v_bf16 = v_fp8.to(torch.bfloat16).contiguous()
    q12 = (torch.randn(T, 12, 256) * 0.1).to(torch.bfloat16)

    sh_t = torch.tensor([1], dtype=torch.int32)
    st_fp8, st_bf16 = [], []
    o_f, m_f, l_f = V2.union_kernel_outputs_v2(
        q12, k_fp8, v_fp8, lbt, positions, seq_end, sel_gid, sh_t, W, kernels=make_v2_cpu_kernels(stats_log=st_fp8)
    )
    o_b, m_b, l_b = V2.union_kernel_outputs_v2(
        q12, k_bf16, v_bf16, lbt, positions, seq_end, sel_gid, sh_t, W, kernels=make_v2_cpu_kernels(stats_log=st_bf16)
    )
    assert torch.equal(o_f[:-2], o_b[:-2]), f"FP8 te_id o mismatch: max={(o_f[:-2] - o_b[:-2]).abs().max().item()}"
    assert torch.equal(m_f[:-2], m_b[:-2]), f"FP8 te_id m mismatch: max={(m_f[:-2] - m_b[:-2]).abs().max().item()}"
    assert torch.equal(l_f[:-2], l_b[:-2]), f"FP8 te_id l mismatch: max={(l_f[:-2] - l_b[:-2]).abs().max().item()}"
    af, ab = st_fp8[-1][1], st_bf16[-1][1]
    # FP8 rev 8 unrolls the flat loop body 8x (BF16 stays untouched at 2x).
    assert len(af["loop_trips"]) == 1 and len(ab["loop_trips"]) == 1
    assert af["loop_trips"][0] >= 1 and af["loop_trips"][0] * 4 >= ab["loop_trips"][0]
    assert af["max_psum_bytes_per_part"] <= 2048
    # Per loop iteration (2 NCs x 4 trips/iter): BF16 runs 16 nc_transpose/trip for K^T + 10 for qT/pT/mlT + 14 nc_matmul;
    # FP8 te_id shifts all 16 K^T nc_transpose/trip into 16 nc_matmul/trip (plus 1-iter prologue each).
    iters_f = af["loop_trips"][0] * 8 * 4 * 2
    iters_b = ab["loop_trips"][0] * 2 * 4 * 2
    assert af["nc_transpose_calls"] * iters_b < ab["nc_transpose_calls"] * iters_f
    assert af["nc_matmul_calls"] * iters_b > ab["nc_matmul_calls"] * iters_f


# ----------------------------------------------------------------------------- 7. SDK 2.33 invariants & nki.simulate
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


def test_real_nki_simulate_k_prep_v2_overflow():
    """Run K_PREP_V2's selective per-group overflow fallback under real `nki.simulate` when the NKI SDK is installed
    (device container). The served composition of all the V2 kernels is simulated by
    `test_qsa_prefill_v27.py::test_real_nki_simulate_v27_self_test`."""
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

    sim_kernels = {"union_prep": _sim(V2K.qsa_prefill_v2_union_prep)}
    # Explicit K_PREP_V2 selective per-group overflow case in real nki.simulate (T=512, W=4 -> nw_p=2, n_grp=2):
    # w=0 g=0 overflows (>4096/>2048), w=0 g=1 sits in raised fast path (3840/~1824), w=2..3 stay skipped!
    T_ov, W_ov, Tw_ov, NL_ov = 512, 4, 128, 8192
    LB_ov = NL_ov // 8
    sel_ov = torch.full((T_ov, 512), -1, dtype=torch.int32)
    lg_all_ov = torch.arange(NL_ov, dtype=torch.int32)
    g0_ov = lg_all_ov + (lg_all_ov & ~7)
    g1_ov = g0_ov | 8
    for r in range(10):
        sel_ov[r] = g0_ov[r * 512:(r + 1) * 512]
        sel_ov[80 + r, :384] = g0_ov[r * 160:r * 160 + 384]
        sel_ov[80 + r, 384:] = g1_ov[:128]
    sel_ov[Tw_ov:, :64] = g0_ov[:64]
    lbt_ov = torch.arange(1, LB_ov + 1, dtype=torch.int32).unsqueeze(0).expand(W_ov, LB_ov).contiguous()
    pos_ov = torch.full((T_ov, 1), 65500, dtype=torch.int32)
    se_ov = torch.full((W_ov, 1), 65536, dtype=torch.int32)
    sh_ov = torch.tensor([[0]], dtype=torch.int32)
    rec_g, uc_g = sim_kernels["union_prep"](sel_ov, lbt_ov, pos_ov, se_ov, sh_ov)
    rec_r, uc_r = V2.union_prep_v2_ref(sel_ov, lbt_ov, pos_ov, se_ov, 0)
    assert int(uc_r[0, 0].item()) >= 5120 and 1536 < int(uc_r[8, 0].item()) <= 2048
    _assert_prep_records_exact(rec_g, uc_g, rec_r, uc_r)
