"""Plan 58: the fused PD_DECODE_8C QSA decode front (`ops/qsa_decode_front_pd.py`, kernels K_F / K_S in
`ops/qsa_decode_front_pd_nki.py`) against today's chain (`qsa_sharded.decode_front`, select "radix", scores "nki"),
at kv_shards 2. Bitwise everywhere: the new kernels run today's per-element instructions in today's order.

- NKI simulator, both shards, every row class of `seq_inputs` (distinct blocks, repeated blocks: exact ties, the
  all-zero block: all-relu-zero rows, < 512 visible groups, position 0, blocks up to the pool's last, all-SINK
  padding rows), verify rows (L = 3) and MTP pass-2 rows (L = 1), C 16k / 64k / 131k:
    masked values == `qsa_decode_scores`' (premise P1: K_F's 12 moving columns give each column today's result),
    candidates == `qsa_topk512v`'s values and `select_masked4`'s gids of its ids, slot by slot,
    groups / vmask == `select_masked4` + `count_threshold` on those candidates.
- the wrapper end to end: `decode_front_pd` vs `decode_front` on both shards with a real 2-rank all-gather (threads)
  and the simulated kernels: q, gate, groups, valid bit for bit.
- neuronx-cc (task image): every entry compiles at the engine's shapes (24 / 30 / 8 rows, C 131k / 262k, pool 27,500
  blocks) with no out-of-bounds-skipping DMA, and the ablation entries' instruction counts add up to the full K_F's
  (rule D1: the scores-only and select-only variants do all of their half's work); BIRSim of K_F / K_S vs BIRSim of
  today's kernels at 24 x 16k.
- CPU: the row-count table, the gid <-> local id maps, the entries' source-hash qualnames.

    python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_front_pd.py -q
"""

from __future__ import annotations

import re
import shutil
import threading

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FP  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd_nki as KF  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_front_scores_contig_nki as KFC  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_count_nki as KC  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_decode_nki as DK  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_decode_select_nki import qsa_topk512v  # noqa: E402

NEURONX_CC = shutil.which("neuronx-cc") is not None
NB_ENGINE = 27500  # PD_DECODE_8C num_blocks
_SIM_LOCK = threading.Lock()


@pytest.fixture(autouse=True)
def ks2():
    SH.configure(2, sink=True)
    yield
    SH.configure(4)


def _np(t):
    import ml_dtypes

    if isinstance(t, torch.Tensor):
        if t.dtype == torch.bfloat16:
            return t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        if t.dtype == torch.float8_e4m3fn:
            dt = getattr(ml_dtypes, "float8_e4m3", ml_dtypes.float8_e4m3fn)
            return t.contiguous().view(torch.uint8).numpy().view(dt)
        return t.contiguous().numpy()
    return t


def _t(a):
    import ml_dtypes

    a = np.asarray(a)
    if a.dtype == ml_dtypes.bfloat16:
        return torch.from_numpy(a.view(np.uint16).copy()).view(torch.bfloat16)
    return torch.from_numpy(np.ascontiguousarray(a))


class Sim:
    """`wrap_nki(nki.jit(kernel))[grid](*torch)` on the NKI simulator (one simulation at a time: shard threads)."""

    def __init__(self, kernel):
        self.k = nki.simulate(nki.jit(kernel))

    def __getitem__(self, grid):
        def call(*args):
            with _SIM_LOCK:
                out = self.k[grid](*[_np(a) for a in args])
            return tuple(_t(o) for o in out) if isinstance(out, (tuple, list)) else _t(out)
        return call


def _pool(nblk, seed=0, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(nblk, 8, 128, generator=g) * 0.5
    if dtype == torch.float8_e4m3fn:
        comp = x.clamp(-200.0, 200.0).to(torch.float8_e4m3fn)
    else:
        comp = x.to(dtype)
    comp[5] = 0
    return comp


def _today_scores(q, comp, lbt, pos, gid):
    """`decode_masked_nki`'s column launches of `qsa_decode_scores` (simulated, chunked <= 64 rows) -> [R, NL]."""
    sc = Sim(DK.qsa_decode_scores)
    row_parts = []
    for r0 in range(0, q.shape[0], SH.DECODE_KERNEL_ROWS):
        r1 = min(q.shape[0], r0 + SH.DECODE_KERNEL_ROWS)
        parts = []
        for c0 in range(0, lbt.shape[1], SH.SCORES_MAX_NLB):
            c1 = min(lbt.shape[1], c0 + SH.SCORES_MAX_NLB)
            parts.append(sc[2](*SH.decode_scores_args(q[r0:r1], comp, lbt[r0:r1, c0:c1], pos[r0:r1],
                                                      gid[c0 * SH.GPB:c1 * SH.GPB])))
        row_parts.append(torch.cat(parts, -1))
    return torch.cat(row_parts, 0)


def _today_radix(masked):
    R = masked.shape[0]
    if R > SH.DECODE_KERNEL_ROWS:
        parts = [_today_radix(masked[r0:r0 + SH.DECODE_KERNEL_ROWS]) for r0 in range(0, R, SH.DECODE_KERNEL_ROWS)]
        return torch.cat([p[0] for p in parts], 0), torch.cat([p[1] for p in parts], 0)
    Rp = SH.radix_launch_rows(R)
    x = masked if Rp == R else torch.cat([masked, masked[:1].expand(Rp - R, -1)], 0)
    idx, val = Sim(qsa_topk512v)[2](x.contiguous())
    return val[:R], idx[:R]


def _bits_equal(a, b):
    if a.dtype == torch.float32:
        return torch.equal(a.view(torch.int32), b.view(torch.int32))
    if a.dtype == torch.bfloat16:
        return torch.equal(a.view(torch.int16), b.view(torch.int16))
    return torch.equal(a, b)


# ------------------------------------------------------------------------------------------ simulator, bitwise
@pytest.mark.parametrize("R,L,C,shard", [(24, 3, 16384, 0), (24, 3, 16384, 1), (8, 1, 16384, 1), (30, 3, 16384, 0),
                                         (12, 3, 65536, 1), (4, 1, 65536, 0), (24, 3, 131072, 1),
                                         (36, 3, 16384, 1), (48, 3, 16384, 0), (16, 1, 16384, 1), (12, 1, 16384, 0),
                                         (64, 4, 16384, 0), (96, 4, 16384, 1), (80, 5, 16384, 0)])
def test_front_bitwise_sim(R, L, C, shard):
    nblk = 300
    comp = _pool(nblk)
    q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=R + C + shard)
    NL = lbt.shape[1] * SH.GPB                                                 # C / 8 local groups at ks2
    gid = SH.gid_table(2 * NL, shard)  # longer than NL: the kernel reads its first NL entries
    cand, masked = Sim(KF.KF_DBG_ENTRIES[L])[2](q, comp, lbt, gid, pos.to(torch.int32))
    want = _today_scores(q, comp, lbt, pos, gid)
    assert _bits_equal(masked, want), int((masked != want).sum())               # P1
    lv, li = _today_radix(want)
    assert FP.cand_set_bad(cand, lv, FP.lgid_of(li, shard)) == (None, None)
    groups, vmask = Sim(KF.qsa_dec_count_emit)[2](cand, torch.cat([cand, cand], 0), pos.to(torch.int32), gid)
    gs, vs = SH.select_masked4(want.view(R, 1, NL), pos.view(R, 1), torch.tensor([shard]),
                               lambda x, k: (lv.view(R, 1, -1), li.view(R, 1, -1)), SH._ag_repeat, SH.count_threshold)
    assert FP.sel_set_bad(groups, vmask, gs, vs) == (None, None)


@pytest.mark.parametrize("R,L,C,comp_dtype,shard", [
    (16, 1, 16384, torch.float8_e4m3fn, 0),
    (16, 1, 65536, torch.float8_e4m3fn, 1),
    (32, 4, 16384, torch.float8_e4m3fn, 1),
    (32, 4, 16384, torch.bfloat16, 0),
    (32, 4, 65536, torch.float8_e4m3fn, 0),
    (48, 4, 16384, torch.float8_e4m3fn, 1),
    (64, 4, 16384, torch.float8_e4m3fn, 0),
    (96, 4, 16384, torch.float8_e4m3fn, 1),
])
def test_front_fp8_and_bf16_shapes_sim(R, L, C, comp_dtype, shard):
    """Bit-exact parity of K_F V2 across R in (16, 32, 48, 64, 96), L in (1, 4), FP8 & BF16 comp_pool."""
    nblk = 300
    comp = _pool(nblk, seed=17 + R, dtype=comp_dtype)
    q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=101 + R + C + shard)
    NL = lbt.shape[1] * SH.GPB
    gid = SH.gid_table(2 * NL, shard)
    cand, masked = Sim(KF.KF_DBG_ENTRIES[L])[2](q, comp, lbt, gid, pos.to(torch.int32))
    want = _today_scores(q, comp, lbt, pos, gid)
    assert _bits_equal(masked, want), int((masked != want).sum())
    lv, li = _today_radix(want)
    assert FP.cand_set_bad(cand, lv, FP.lgid_of(li, shard)) == (None, None)
    groups, vmask = Sim(KF.qsa_dec_count_emit)[2](cand, torch.cat([cand, cand], 0), pos.to(torch.int32), gid)
    gs, vs = SH.select_masked4(want.view(R, 1, NL), pos.view(R, 1), torch.tensor([shard]),
                               lambda x, k: (lv.view(R, 1, -1), li.view(R, 1, -1)), SH._ag_repeat, SH.count_threshold)
    assert FP.sel_set_bad(groups, vmask, gs, vs) == (None, None)


@pytest.mark.parametrize("R,L,comp_dtype", [(16, 1, torch.float8_e4m3fn), (32, 4, torch.float8_e4m3fn),
                                            (32, 4, torch.bfloat16)])
def test_front_short_pad_and_adversarial_ties_sim(R, L, comp_dtype):
    """Verify (1) zero-fallback fast path on gauss + zero + few + exact nvl==512 boundary + pos0 + pad,
    (2) asymmetric exact ties on only program 1 (B08 cross-core sendrecv fallback sync + lowest-id tie break), and
    (3) standalone `qsa_dec_front_sel` including non-monotone adversarial rows."""
    C, nblk, shard = 16384, 300, 1
    NL = C // SH.TOK_PER_SB * SH.GPB
    comp = _pool(nblk, seed=31, dtype=comp_dtype)
    gid = SH.gid_table(NL, shard)

    # 1. All-fast-path batch (no ties): gauss, zero, few, exact nvl==512 boundary, pos0, pad
    q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=41,
                                cls=("gauss", "zero", "few", "pos0", "pad", "last", "gauss", "pad"))
    # Set sequence 2 (and 3/4 for L=1) to exact nvl == 511, 512 (low/high), 513 boundaries
    b_pos = [4 * (1015 + 8 * shard) - 1, 4 * (1016 + 8 * shard) - 1,
             4 * (1024 + 8 * shard) - 1, 4 * (1025 + 8 * shard) - 1]
    if L == 1:
        pos[2], pos[3], pos[5] = b_pos[0], b_pos[2], b_pos[3]
    else:
        for j in range(L):
            pos[2 * L + j] = b_pos[j % len(b_pos)]
    cand, masked = Sim(KF.KF_DBG_ENTRIES[L])[2](q, comp, lbt, gid, pos.to(torch.int32))
    want = _today_scores(q, comp, lbt, pos, gid)
    assert _bits_equal(masked, want)
    lv, li = _today_radix(want)
    assert FP.cand_set_bad(cand, lv, FP.lgid_of(li, shard)) == (None, None)

    # 2. Asymmetric adversarial ties: program 0 is tie-free gauss; program 1 has >512 exact ties straddling rank 512
    q2, lbt2, pos2 = FP.seq_inputs(R, L, C, nblk, seed=43, cls=("gauss",))
    # Force the last sequence (owned by program 1) to repeat one block across >1,000 groups
    lbt2[-L:, :] = lbt2[-L, 0]
    cand2, masked2 = Sim(KF.KF_DBG_ENTRIES[L])[2](q2, comp, lbt2, gid, pos2.to(torch.int32))
    want2 = _today_scores(q2, comp, lbt2, pos2, gid)
    assert _bits_equal(masked2, want2)
    lv2, li2 = _today_radix(want2)
    assert FP.cand_set_bad(cand2, lv2, FP.lgid_of(li2, shard)) == (None, None)


@pytest.mark.parametrize("comp_dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_scores_xray_and_candidates_bitwise_sim(comp_dtype):
    """Verify all C=262k `_scores_contig` candidate variants (L=4 & L=1) are 100% bit-exact vs baseline `scores_k16`
    and `_today_scores` on `nki.simulate` (FP8 & BF16), and verify all 11 X-Ray ablations run cleanly."""
    C, nblk, shard = 16384, 300, 1
    comp = _pool(nblk, seed=733, dtype=comp_dtype)
    NL = (C // SH.TOK_PER_SB) * SH.GPB
    gid = SH.gid_table(NL, shard)

    # L=4 (R=32 -> 8 seqs, 4 seqs/NC)
    R4, L4 = 32, 4
    q4, lbt4, pos4 = FP.seq_inputs(R4, L4, C, nblk, seed=811)
    cs4, ss4 = _build_comp_slot(comp, lbt4, L4)
    want4 = _today_scores(q4, comp, lbt4, pos4, gid)
    base4 = Sim(KFC.qsa_dec_front_contig_l4_scores_k16)[2](q4, cs4, ss4, gid, pos4.to(torch.int32))
    assert _bits_equal(base4, want4)
    for nm in KFC.SCORES_OPT_CANDIDATES_L4:
        got = Sim(getattr(KFC, nm))[2](q4, cs4, ss4, gid, pos4.to(torch.int32))
        assert _bits_equal(got, base4), f"L4 bitwise mismatch on {nm} ({comp_dtype})"

    # L=1 (R=8 -> 8 seqs, 4 seqs/NC)
    R1, L1 = 8, 1
    q1, lbt1, pos1 = FP.seq_inputs(R1, L1, C, nblk, seed=821)
    cs1, ss1 = _build_comp_slot(comp, lbt1, L1)
    want1 = _today_scores(q1, comp, lbt1, pos1, gid)
    base1 = Sim(KFC.qsa_dec_front_contig_l1_scores_k16)[2](q1, cs1, ss1, gid, pos1.to(torch.int32))
    assert _bits_equal(base1, want1)
    for nm in KFC.SCORES_OPT_CANDIDATES_L1:
        got = Sim(getattr(KFC, nm))[2](q1, cs1, ss1, gid, pos1.to(torch.int32))
        assert _bits_equal(got, base1), f"L1 bitwise mismatch on {nm} ({comp_dtype})"

    # Smoke all 11 X-Ray ablations (finite non-NaN live sinks with exact expected shape)
    if comp_dtype == torch.float8_e4m3fn:
        for nm in KFC.SCORES_XRAY_ABLATIONS:
            is_l1 = "_l1_" in nm
            args = (q1, cs1, ss1, gid, pos1.to(torch.int32)) if is_l1 else (q4, cs4, ss4, gid, pos4.to(torch.int32))
            out = Sim(getattr(KFC, nm))[2](*args)
            exp_shape = (R1 if is_l1 else R4, NL) if nm.endswith("_nodma") else (2, 128, 8)
            assert tuple(out.shape) == exp_shape, (nm, out.shape, exp_shape)
            assert bool(torch.isfinite(out).all()), f"non-finite output on {nm}"


@pytest.mark.parametrize("comp_dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_scores_te_id_bitwise_sim(comp_dtype):
    """Verify zero-cast TensorE FP8 `te_id_*` + `alt_cast_clean` are 100% bit-exact (0 fp32 bit diffs) vs
    baseline `scores_k16` on `nki.simulate` (FP8 incl. explicit `-0.0` bytes, and BF16), plus `xray_te_id_only`."""
    C, nblk, shard = 16384, 300, 1
    comp = _pool(nblk, seed=907, dtype=comp_dtype)
    comp[6] = -0.0
    NL = (C // SH.TOK_PER_SB) * SH.GPB
    gid = SH.gid_table(NL, shard)

    for R, L, base_fn, cands, seed in (
        (32, 4, KFC.qsa_dec_front_contig_l4_scores_k16, KFC.SCORES_TE_GUARANTEED_L4, 911),
        (8, 1, KFC.qsa_dec_front_contig_l1_scores_k16, KFC.SCORES_TE_GUARANTEED_L1, 919),
    ):
        q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=seed)
        lbt[0:L, 0] = 6  # include explicit -0.0 block
        cs, ss = _build_comp_slot(comp, lbt, L)
        base = Sim(base_fn)[2](q, cs, ss, gid, pos.to(torch.int32))
        for nm in cands:
            got = Sim(getattr(KFC, nm))[2](q, cs, ss, gid, pos.to(torch.int32))
            assert _bits_equal(got, base), f"L={L} bitwise mismatch on {nm} ({comp_dtype})"
        if L == 4 and comp_dtype == torch.float8_e4m3fn:
            sk = Sim(KFC.qsa_dec_front_contig_l4_xray_te_id_only)[2](q, cs, ss, gid, pos.to(torch.int32))
            assert tuple(sk.shape) == (2, 128, 8) and bool(torch.isfinite(sk).all())
            sk_ne = Sim(KFC.qsa_dec_front_contig_l4_xray_te_id_noepi)[2](q, cs, ss, gid, pos.to(torch.int32))
            assert tuple(sk_ne.shape) == (2, 128, 8) and bool(torch.isfinite(sk_ne).all())

    # High-act eviction sweep (`ev75`/`ev875`/`ev100`/`ev100_k16`/`ev875_epi`) bitwise parity
    for R, L, base_fn, cands, seed in (
        (32, 4, KFC.qsa_dec_front_contig_l4_scores_k16, KFC.SCORES_TE_SWEEP_GUARANTEED_L4, 929),
        (8, 1, KFC.qsa_dec_front_contig_l1_scores_k16, KFC.SCORES_TE_SWEEP_GUARANTEED_L1, 937),
    ):
        q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=seed)
        lbt[0:L, 0] = 6
        cs, ss = _build_comp_slot(comp, lbt, L)
        base = Sim(base_fn)[2](q, cs, ss, gid, pos.to(torch.int32))
        for nm in cands:
            got = Sim(getattr(KFC, nm))[2](q, cs, ss, gid, pos.to(torch.int32))
            assert _bits_equal(got, base), f"L={L} bitwise mismatch on {nm} ({comp_dtype})"


@pytest.mark.parametrize("comp_dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_kf_te_id_polish_and_full_kf_bitwise_sim(comp_dtype):
    """Verify final `te_id` micro-polish scores-only entries (covering all `k % 8` eviction ratios on 8 items/NC)
    AND full production `K_F` `qsa_dec_front_contig_te_l*_{768,640,576}_dbg` (FP8 + BF16 fallback, `-0.0`, `all_pad`,
    200-way in-candidate tie, 800-way fallback tie, and downstream `K_S` V4) are 100% bit-exact vs legacy."""
    C, nblk, shard = 16384, 300, 1
    comp = _pool(nblk, seed=1009, dtype=comp_dtype)
    comp[6] = -0.0
    NLB = C // SH.TOK_PER_SB
    NL = NLB * SH.GPB
    gid = SH.gid_table(NL, shard)

    # Polish scores-only entries (R=32/L=4 and R=8/L=1 both give 4 seqs/NC x 2 chunks = 8 items/NC -> all k % 8!)
    for R, L, base_fn, cands, seed in (
        (32, 4, KFC.qsa_dec_front_contig_l4_scores_k16, KFC.SCORES_TE_POLISH_L4, 1013),
        (8, 1, KFC.qsa_dec_front_contig_l1_scores_k16, KFC.SCORES_TE_POLISH_L1, 1019),
    ):
        q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=seed)
        lbt[0:L, 0] = 6
        cs, ss = _build_comp_slot(comp, lbt, L)
        base = Sim(base_fn)[2](q, cs, ss, gid, pos.to(torch.int32))
        for nm in cands:
            got = Sim(getattr(KFC, nm))[2](q, cs, ss, gid, pos.to(torch.int32))
            assert _bits_equal(got, base), f"L={L} polish bitwise mismatch on {nm} ({comp_dtype})"

    # Full production K_F `te_id` entries vs legacy contiguous entries
    shapes = (
        ((32, 4, ("768", "640", "576")), (8, 1, ("768", "640", "576")), (20, 5, ("768",)), (12, 3, ("768",)))
        if comp_dtype == torch.float8_e4m3fn
        else ((32, 4, ("768",)), (8, 1, ("768",)))
    )
    for R, L, k2_tags in shapes:
        q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=1021 + L)
        lbt[0:L, 0] = 6
        cs, ss = _build_comp_slot(comp, lbt, L)
        for tag in k2_tags:
            leg_nm = f"qsa_dec_front_contig_l{L}_dbg" if tag == "768" else f"qsa_dec_front_contig_l{L}_{tag}_dbg"
            te_nm = f"qsa_dec_front_contig_te_l{L}_{tag}_dbg"
            c_ref, m_ref = Sim(getattr(KFC, leg_nm))[2](q, cs, ss, gid, pos.to(torch.int32))
            c_te, m_te = Sim(getattr(KFC, te_nm))[2](q, cs, ss, gid, pos.to(torch.int32))
            assert _bits_equal(m_te, m_ref), (te_nm, comp_dtype)
            assert FP.cand_set_bad(c_te, c_ref[0], c_ref[1]) == (None, None), (te_nm, comp_dtype)

    # FP8 hard-tie + pad + all_pad + downstream K_S V4 check at R=32, L=4
    if comp_dtype == torch.float8_e4m3fn:
        R, L, nseq = 32, 4, 8
        q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=1031)
        cs, ss = _build_comp_slot(comp, lbt, L)
        cs = torch.cat([cs, torch.zeros(2, NLB, SH.GPB, Q.IDX_DIM, dtype=comp_dtype)], dim=0)
        cs[nseq + 2, :50] = 2.0
        cs[nseq + 2, 50:75] = 1.0    # 200-way tie straddling rank 512 (in-candidate)
        cs[nseq + 3, :50] = 2.0
        cs[nseq + 3, 50:150] = 1.0   # 800-way tie straddling rank 512 (per-tile fallback)
        ss[1], ss[2], ss[nseq - 1] = 0, nseq + 2, nseq + 3
        pos[1 * L:2 * L] = 0
        pos[2 * L:3 * L] = C - 4
        pos[(nseq - 1) * L:nseq * L] = C - 4
        q[2 * L:3 * L] = 0.25
        q[(nseq - 1) * L:nseq * L] = 0.25
        ks = Sim(KF.qsa_dec_count_emit_v4_fori)[2]
        for p_use, ss_use in ((pos.to(torch.int32), ss),
                              (torch.zeros(R, dtype=torch.int32), torch.zeros(nseq, dtype=torch.int32))):
            c_ref, m_ref = Sim(KFC.qsa_dec_front_contig_l4_dbg)[2](q, cs, ss_use, gid, p_use)
            c_te, m_te = Sim(KFC.qsa_dec_front_contig_te_l4_768_dbg)[2](q, cs, ss_use, gid, p_use)
            assert _bits_equal(m_te, m_ref)
            assert FP.cand_set_bad(c_te, c_ref[0], c_ref[1]) == (None, None)
            g_ref, v_ref = ks(c_ref, torch.cat([c_ref, c_ref], 0), p_use, gid)
            g_te, v_te = ks(c_te, torch.cat([c_te, c_te], 0), p_use, gid)
            assert torch.equal(g_te, g_ref) and _bits_equal(v_te, v_ref)


def test_front_sel_adversarial_nonmonotone_sim():
    """Standalone `qsa_dec_front_sel`: exact parity on gauss, nvl<512, nvl==512, exact fp32 ties, bf16-high-bit ties,
    and a non-monotone row with >NEG values past col 512 (must NOT trigger the short-row shortcut)."""
    R, NL, shard = 16, 2048, 0
    g = torch.Generator().manual_seed(77)
    x = torch.randn(R, NL, generator=g, dtype=torch.float32)
    x[0, :] = Q._NEG                                           # all pad
    x[1, 100:] = Q._NEG                                        # nvl = 100 < 512
    x[2, 512:] = Q._NEG                                        # nvl = 512 exact
    x[3, :] = Q._NEG
    x[3, :100] = 2.0
    x[3, 600:620] = 3.0                                        # non-monotone: >NEG past col 512!
    x[4, :900] = 1.5                                           # 900 exact fp32 ties straddling rank 512
    x[5, :900] = torch.linspace(1.0, 1.0 + 1e-4, 900)          # 900 distinct fp32 values sharing bf16 high 16 bits
    gid = SH.gid_table(NL, shard)
    cand = Sim(KF.qsa_dec_front_sel)[2](x, gid)
    lv, li = _today_radix(x)
    assert FP.cand_set_bad(cand, lv, FP.lgid_of(li, shard)) == (None, None)


def test_front_sel_incandidate_tiebreak_zero_fallback_sim():
    """Prove `qsa_dec_front_sel_probe` (fallback OFF) certifies ok == 1 (ZERO fallback trips!) and produces bit-exact
    lowest-id tie-breaking across cge in {512, 513, 521, 561, 711} exact positive/negative ties right at rank 512,
    as well as short/pad rows, while cleanly rejecting H == kmin (>= 300 ties) rows with ok == 0."""
    R, NL, shard = 16, 2048, 1
    g = torch.Generator().manual_seed(123)
    # Build 16 rows where ALL rows must pass ok == 1 with ZERO fallback:
    # distinct negative background (-2.0 .. -1.0), 500 strictly larger positive winners (> 10.0), and varying tie counts
    # right at threshold t = 5.0 scattered across non-contiguous columns (including col 0 and col NL - 1).
    x = torch.linspace(-2.0, -1.0, NL, dtype=torch.float32).unsqueeze(0).expand(R, NL).clone()
    tie_specs = [
        (511, 2, 5.0),     # cge = 513 (2-way tie at rank 512, need = 1)
        (510, 5, 5.0),     # cge = 515 (5-way tie, need = 2)
        (500, 20, 5.0),    # cge = 520 (20-way tie, need = 12)
        (480, 50, 5.0),    # cge = 530 (50-way tie, need = 32)
        (460, 100, 5.0),   # cge = 560 (100-way tie, need = 52)
        (400, 200, 5.0),   # cge = 600 (200-way tie, need = 112)
        (511, 50, -0.5),   # cge = 561 (negative threshold tie, need = 1)
        (500, 61, 3.25),   # cge = 561 (positive threshold tie, need = 12)
    ]
    for r, (n_above, n_tie, tval) in enumerate(tie_specs):
        perm = torch.randperm(NL, generator=g)
        x[r, perm[:n_above]] = 10.0 + torch.linspace(0.01, 5.0, n_above)
        tie_cols = perm[n_above:n_above + n_tie]
        if r == 0:  # explicitly force tie between col 0 and col NL - 1 (tests bit-0 and top-bit bisection bounds)
            x[r, :] = torch.linspace(-2.0, -1.0, NL, dtype=torch.float32)
            x[r, 1:512] = 10.0 + torch.linspace(0.01, 5.0, 511)
            x[r, 0] = tval
            x[r, NL - 1] = tval
        else:
            x[r, tie_cols] = tval
    # Rows 8..15: tie-free gauss, pad, few, nvl==512, zero-like (-gid * 1e-30), plus more rank-512 ties on prog 1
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
    cand, ok = Sim(KF.qsa_dec_front_sel_probe)[2](x, gid)
    assert bool((ok == 1.0).all()), f"expected ok == 1 on all 16 rows (0 fallback trips), got {ok.flatten().tolist()}"
    lv, li = _today_radix(x)
    assert FP.cand_set_bad(cand, lv, FP.lgid_of(li, shard)) == (None, None)

    # Now verify H == kmin (>= 300 ties) cleanly sets ok == 0 on probe and recovers bit-exact via fallback
    x_ov = x.clone()
    x_ov[3, :850] = 5.0
    _, ok_ov = Sim(KF.qsa_dec_front_sel_probe)[2](x_ov, gid)
    assert float(ok_ov[3, 0].item()) == 0.0
    cand_ov = Sim(KF.qsa_dec_front_sel)[2](x_ov, gid)
    lv_ov, li_ov = _today_radix(x_ov)
    assert FP.cand_set_bad(cand_ov, lv_ov, FP.lgid_of(li_ov, shard)) == (None, None)


def test_l1_entry_on_l3_rows_sim():
    """R = 12 is B4's verify (L = 3 layout) and B12's MTP pass 2 (L = 1): K_F at L = 1 on the L = 3 layout gives the
    L = 3 entry's candidates and masked values bit for bit (each row reads its own copy of its sequence's table)."""
    R, C, nblk = 12, 16384, 300
    comp = _pool(nblk, seed=8)
    q, lbt, pos = FP.seq_inputs(R, 3, C, nblk, seed=13)
    gid = SH.gid_table(lbt.shape[1] * SH.GPB, 1)
    c3, m3 = Sim(KF.KF_DBG_ENTRIES[3])[2](q, comp, lbt, gid, pos.to(torch.int32))
    c1, m1 = Sim(KF.KF_DBG_ENTRIES[1])[2](q, comp, lbt, gid, pos.to(torch.int32))
    assert _bits_equal(m1, m3) and _bits_equal(c1, c3)


def test_count_emit_two_shards_sim():
    """K_S on two different shards' candidates (rank 0's and rank 1's K_F outputs): each rank's groups / vmask ==
    `select_masked4` with the real 2-rank all-gather; the shard-1-owned open groups' tails only on shard 1."""
    R, L, C, nblk = 24, 3, 16384, 300
    comp = _pool(nblk, seed=3)
    q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=5)
    NL = lbt.shape[1] * SH.GPB
    kf = Sim(KF.KF_ENTRIES[L])
    gids = [SH.gid_table(NL, s) for s in (0, 1)]
    lbts = [lbt, torch.roll(lbt, 7, dims=1)]                                     # different blocks per shard
    cands = [kf[2](q, comp, lbts[s], gids[s], pos.to(torch.int32)) for s in (0, 1)]
    allc = torch.cat(cands, 0)
    ks = Sim(KF.qsa_dec_count_emit)
    masked = [_today_scores(q, comp, lbts[s], pos, gids[s]) for s in (0, 1)]
    radix = [_today_radix(m) for m in masked]
    for s in (0, 1):
        groups, vmask = ks[2](cands[s], allc, pos.to(torch.int32), gids[s])

        def ag(x, s=s):  # the real 2-rank all-gather of select_masked4's [lv, lgid] stack: rank 1 - s's radix output
            lv_o, li_o = radix[1 - s]
            other = torch.stack([lv_o.view(R, 1, -1), FP.lgid_of(li_o, 1 - s).view(R, 1, -1)], dim=-1)
            assert other.shape == x.shape, (other.shape, x.shape)
            return torch.cat([x, other] if s == 0 else [other, x], 0)

        lv, li = radix[s]
        gs, vs = SH.select_masked4(masked[s].view(R, 1, NL), pos.view(R, 1), torch.tensor([s]),
                                   lambda x, k: (lv.view(R, 1, -1), li.view(R, 1, -1)), ag, SH.count_threshold)
        assert FP.sel_set_bad(groups, vmask, gs, vs) == (None, None), s


def _assert_compacted(groups_c, vmask_c, groups_u, vmask_u, *, order_sensitive: bool = True):
    """Verify compacted K_S' outputs against uncompacted K_S outputs: identical open group & causal tail, contiguous
    front-packed `[0..n_valid)` valid slots (ascending slot order when `order_sensitive=True`, exact multiset when
    comparing against radix-ordered reference), and zero-padded `[n_valid..512)`."""
    R = groups_u.shape[0]
    gc, gu = groups_c.reshape(R, -1).to(torch.int32), groups_u.reshape(R, -1).to(torch.int32)
    vc, vu = vmask_c.reshape(R, -1), vmask_u.reshape(R, -1).to(torch.bfloat16)
    K = SH.K_SEL
    assert torch.equal(gc[:, K], gu[:, K]), "open group mismatch"
    assert _bits_equal(vc[:, K * Q.RATIO:], vu[:, K * Q.RATIO:]), "causal tail mismatch"
    for r in range(R):
        v_slot = vu[r, :K * Q.RATIO].view(K, Q.RATIO)[:, 0] > 0.5
        nv = int(v_slot.sum().item())
        want_v = torch.zeros(K * Q.RATIO, dtype=torch.bfloat16)
        if nv > 0:
            want_v[:nv * Q.RATIO] = 1.0
        assert _bits_equal(vc[r, :K * Q.RATIO], want_v), (r, nv)
        if nv < K:
            assert not bool((gc[r, nv:K] != 0).any()), (r, nv)
        if nv > 0:
            if order_sensitive:
                assert torch.equal(gc[r, :nv], gu[r, :K][v_slot]), (r, nv)
            else:
                assert torch.equal(torch.sort(gc[r, :nv]).values,
                                   torch.sort(gu[r, :K][v_slot]).values), (r, nv)


@pytest.mark.parametrize("R", [4, 8, 16, 24, 32, 48, 64, 96, 128])
def test_count_emit_compact_sim(R):
    """K_S' (`qsa_dec_count_emit_compact`) across every wave shape (W=1, W=2, W=3, [2, 2] multi-wave) with two
    different shards' candidates: front-packed local groups match uncompacted K_S in ascending slot order."""
    C = 16384
    NL = C // 8
    g = torch.Generator().manual_seed(700 + R)
    cands = []
    for s in (0, 1):
        vals = torch.randn(R, SH.K_SEL, generator=g) * 3.0
        ids = torch.stack([torch.randperm(NL, generator=g)[:SH.K_SEL] for _ in range(R)]).to(torch.int32)
        cands.append(torch.stack([vals, FP.lgid_of(ids, s)], 0))
    allc = torch.cat(cands, 0)
    pos = torch.randint(0, C, (R,), generator=g, dtype=torch.int32)
    pos[0] = 0
    ks_u = Sim(KF.qsa_dec_count_emit)
    ks_c = Sim(KF.qsa_dec_count_emit_compact)
    for s in (0, 1):
        gid = SH.gid_table(NL, s)
        gu, vu = ks_u[2](cands[s], allc, pos, gid)
        gc, vc = ks_c[2](cands[s], allc, pos, gid)
        _assert_compacted(gc, vc, gu, vu)


@pytest.mark.parametrize("shard", [0, 1])
def test_count_emit_compact_edge_counts_sim(shard):
    """K_S' front-packing across every exact valid-count boundary {0, 1, 127, 128, 129, 255, 256, 257, 383, 384, 385,
    511, 512} with valid entries scattered across all 4 quarters of each row."""
    nvs = [0, 1, 127, 128, 129, 255, 256, 257, 383, 384, 385, 511, 512, 0, 256, 512]
    R, K = len(nvs), SH.K_SEL
    g = torch.Generator().manual_seed(91 + shard)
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
    gc, vc = Sim(KF.qsa_dec_count_emit_compact)[2](c_own, allc, pos, gid)
    _assert_compacted(gc, vc, gu, vu)
    got_nvs = [int((vc[r, :K * Q.RATIO].view(K, Q.RATIO)[:, 0] > 0.5).sum().item()) for r in range(R)]
    assert got_nvs == nvs


@pytest.mark.parametrize("R", [16, 64, 96])
def test_count_emit_v3_ties_and_edge_keys_sim(R):
    """K_S / K_S' V3 across all three QP regimes (R=16: QP=4/bf16, R=64: QP=2/bf16, R=96: QP=1/f32): verifies bitwise
    equality against `qsa_sharded.count_threshold` on hard FP32 edge keys (exact ties, mixed -0.0/+0.0 ties, all-0.0,
    all-NEG, extreme negative -1e35 / positive +1e35, subnormals, asymmetric LNC2 reg_tie=0 vs reg_tie=1 programs),
    and verifies `qsa_dec_count_emit_compact` == `qsa_dec_count_emit_compact_force_gid` bit-for-bit."""
    C, NL, K = 16384, 2048, SH.K_SEL
    g = torch.Generator().manual_seed(900 + R)
    vals = [torch.randn(R, K, generator=g) * 5.0 for _ in (0, 1)]
    ids = [torch.stack([torch.randperm(NL, generator=g)[:K] for _ in range(R)]).to(torch.int32) for _ in (0, 1)]
    # Prog 0 rows (0..R//2-1): tie-free distinct Gaussian + extreme values (reg_tie = 0 on prog 0!)
    vals[0][0] = torch.linspace(-1e29, -1e20, K, dtype=torch.float32)
    vals[1][0] = torch.linspace(-5e28, -2e20, K, dtype=torch.float32)
    vals[0][1] = torch.linspace(1e20, 1e35, K, dtype=torch.float32)
    vals[1][1] = torch.linspace(2e20, 5e34, K, dtype=torch.float32)
    vals[0][2] = torch.full((K,), Q._NEG, dtype=torch.float32)  # all-NEG (on = False, still reg_tie = 0!)
    vals[1][2] = torch.full((K,), Q._NEG, dtype=torch.float32)
    vals[0][3] = torch.linspace(1e-42, 1e-36, K, dtype=torch.float32)  # subnormals
    vals[1][3] = torch.linspace(-1e-36, -1e-42, K, dtype=torch.float32)
    # Prog 1 rows (R//2..R-1): forced ties (reg_tie = 1 on prog 1 -> asymmetric LNC2 fori_loop!)
    r_p1 = R // 2
    vals[0][r_p1] = torch.full((K,), 1.25, dtype=torch.float32)  # 1024-way exact tie
    vals[1][r_p1] = torch.full((K,), 1.25, dtype=torch.float32)
    vals[0][r_p1 + 1] = torch.full((K,), -0.0, dtype=torch.float32)  # mixed -0.0 / +0.0 tie
    vals[1][r_p1 + 1] = torch.full((K,), +0.0, dtype=torch.float32)
    vals[0][r_p1 + 2] = torch.cat([torch.full((200,), 3.0), torch.full((200,), -2.5), torch.full((112,), -9.0)])
    vals[1][r_p1 + 2] = torch.cat([torch.full((100,), 3.0), torch.full((300,), -2.5), torch.full((112,), -9.0)])
    vals[0][r_p1 + 3] = torch.full((K,), 0.0, dtype=torch.float32)  # all +0.0
    vals[1][r_p1 + 3] = torch.full((K,), 0.0, dtype=torch.float32)

    cands = [torch.stack([vals[s], FP.lgid_of(ids[s], s)], 0) for s in (0, 1)]
    allc = torch.cat(cands, 0)
    pos = torch.randint(0, C, (R,), generator=g, dtype=torch.int32)
    pos[0], pos[r_p1] = 0, 100
    ks_u = Sim(KF.qsa_dec_count_emit)
    ks_c = Sim(KF.qsa_dec_count_emit_compact)
    ks_fg = Sim(KF.qsa_dec_count_emit_compact_force_gid)

    # Exact PyTorch reference via `qsa_sharded.count_threshold` on all 1024 candidates
    cv_all = torch.cat([vals[0], vals[1]], -1).view(R, 1, 2 * K)
    cg_all = torch.cat([cands[0][1], cands[1][1]], -1).view(R, 1, 2 * K)
    thr_r, on_r, gs_r = SH.count_threshold(cv_all, cg_all, KF.GID_BITS)
    for s in (0, 1):
        gid = SH.gid_table(NL, s)
        gu, vu = ks_u[2](cands[s], allc, pos, gid)
        gc, vc = ks_c[2](cands[s], allc, pos, gid)
        gfg, vfg = ks_fg[2](cands[s], allc, pos, gid)
        # Check uncompacted K_S V3 against `count_threshold` reference on slots 0..511
        lv, lg = cands[s][0].view(R, 1, K), cands[s][1].view(R, 1, K)
        gvalid = (lv > thr_r) | ((lv == thr_r) & on_r & (lg <= gs_r))
        want_li = torch.where(gvalid, FP.local_of(lg), torch.zeros_like(ids[s].view(R, 1, K))).view(R, K)
        want_vm = gvalid.view(R, K).repeat_interleave(Q.RATIO, -1).to(torch.bfloat16)
        assert torch.equal(gu[:, :K], want_li), (R, s)
        assert _bits_equal(vu[:, :K * Q.RATIO], want_vm), (R, s)
        # Check compacted K_S' V3 == uncompacted K_S V3 front-packed AND == force_gid bit-for-bit
        _assert_compacted(gc, vc, gu, vu)
        assert torch.equal(gc, gfg) and _bits_equal(vc, vfg), (R, s)


def _build_comp_slot(comp, lbt, L):
    """Gather per-sequence contiguous `comp_slot [nseq + 2, NLB, 8, 128]` and `seq_slots [nseq]` int32."""
    R, NLB = lbt.shape
    nseq = R // L
    cs = torch.zeros(nseq + 2, NLB, SH.GPB, Q.IDX_DIM, dtype=comp.dtype)
    for b in range(nseq):
        cs[b + 1] = comp[lbt[b * L].long()]
    return cs, torch.arange(1, nseq + 1, dtype=torch.int32)


def test_kf_v4_r96_l4_contig_and_ties_sim():
    """GO #1: Contiguous `comp_slot` K_F (`k2=768`, `k2=640`, `k2=576`) at `R=96, L=4`, FP8 `comp_slot`,
    verified 100% bit-exact against paged `_today_scores` + `_today_radix` across all row classes."""
    R, L, C, nblk, shard = 96, 4, 16384, 300, 1
    comp = _pool(nblk, seed=511, dtype=torch.float8_e4m3fn)
    q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=612)
    cs, seq_slots = _build_comp_slot(comp, lbt, L)
    NL = lbt.shape[1] * SH.GPB
    gid = SH.gid_table(NL, shard)
    want = _today_scores(q, comp, lbt, pos, gid)
    lv, li = _today_radix(want)
    lg = FP.lgid_of(li, shard)
    for fn in (KFC.qsa_dec_front_contig_l4_dbg, KFC.qsa_dec_front_contig_l4_640_dbg,
               KFC.qsa_dec_front_contig_l4_576_dbg):
        cand, masked = Sim(fn)[2](q, cs, seq_slots, gid, pos.to(torch.int32))
        assert _bits_equal(masked, want), fn.__name__
        assert FP.cand_set_bad(cand, lv, lg) == (None, None), fn.__name__


def test_kf_v4_r96_bf16_ties_and_pertile_fallback_sim():
    """GO #1: Verify at `R=96` (`Rp=48`, Radix-3 `lo16`+`lstar`, `dbl_p1=True`, `per_tile_fb=True`):
      1. Rows with 80 / 140 / 220 distinct FP32 values sharing rank-512 BF16 high-16 bits FAIL `k2=576` (`ok==0`)
         yet CERTIFY with ZERO fallback on `k2=768` (`ok==1`) and match `_today_radix` bit-for-bit!
      2. Exact FP32 ties (col 0 vs NL-1, positive & negative thresholds) + short/pad/zero rows pass bit-exact.
      3. Asymmetric >300-way tie on ONLY 1 tile (tile 4 on prog 1) triggers `per_tile_fb` dynamic 1-tile fallback
         and recovers 100% bit-exact!
      4. Non-8-multiple `Rp` (`R=40 -> Rp=20 = 2 full tiles + 4 tail rows`) recovers both full-tile & tail fallbacks."""
    R, NL, shard = 96, 2048, 1
    g = torch.Generator().manual_seed(2025)
    x = torch.randn(R, NL, generator=g, dtype=torch.float32) * 0.5 + 1.0
    # Inject BF16-high-16-bit buckets spanning rank 512 with totals 580, 650, 740:
    #   - all 3 fail k2=576 (ok_576==0), rows 17 & 55 fail k2=640 (ok_640==0), ALL 96 pass k2=768 (ok_768==1)!
    for r, n_bkt in ((0, 80), (17, 150), (55, 240)):
        x[r] = torch.linspace(-2.0, -1.0, NL, dtype=torch.float32)
        perm = torch.randperm(NL, generator=g)
        x[r, perm[:500]] = 8.0 + torch.linspace(0.01, 4.0, 500)
        # All `n_bkt` values share exact BF16 high-16 bits of 4.0 (0x40800000 .. 0x4080FFFF)!
        bkt_bits = (0x40800000 + torch.linspace(0, 65000, n_bkt).to(torch.int32)).view(torch.float32)
        x[r, perm[500:500 + n_bkt]] = bkt_bits
    # Exact FP32 ties at rank 512 (tests Radix-3 `lstar` lowest-id tie-break at Rp=48!)
    x[2] = torch.linspace(-2.0, -1.0, NL, dtype=torch.float32)
    x[2, 1:512] = 10.0 + torch.linspace(0.01, 5.0, 511)
    x[2, 0] = 5.0
    x[2, NL - 1] = 5.0
    x[3] = torch.linspace(-3.0, -2.0, NL, dtype=torch.float32)
    x[3, :500] = 6.0 + torch.linspace(0.01, 3.0, 500)
    x[3, 500:540] = -0.5  # negative threshold tie
    # Short / pad / zero-like rows
    x[4, :] = Q._NEG
    x[5, 100:] = Q._NEG
    x[6, 512:] = Q._NEG
    x[7] = -SH.gid_table(NL, shard) * Q._TIE_EPS

    gid = SH.gid_table(NL, shard)
    _, ok_576 = Sim(KF.qsa_dec_front_sel_v4_nosb_576_probe)[2](x, gid)
    _, ok_640 = Sim(KF.qsa_dec_front_sel_v4_nosb_640_probe)[2](x, gid)
    cand_768_p, ok_768 = Sim(KF.qsa_dec_front_sel_v4_nosb_768_probe)[2](x, gid)
    assert float(ok_576[0, 0]) == 0.0 and float(ok_576[17, 0]) == 0.0 and float(ok_576[55, 0]) == 0.0
    assert float(ok_640[0, 0]) == 1.0 and float(ok_640[17, 0]) == 0.0 and float(ok_640[55, 0]) == 0.0
    assert bool((ok_768 == 1.0).all()), f"expected ok==1 for all 96 rows on k2=768, failed rows={(ok_768[:,0]==0).nonzero().flatten().tolist()}"
    lv, li = _today_radix(x)
    lg = FP.lgid_of(li, shard)
    assert FP.cand_set_bad(cand_768_p, lv, lg) == (None, None)

    # Full kernel with asymmetric 1-tile fallback (tile 4 on prog 1 = rows 80..87 -> row 83 has 800 ties!)
    x_fb = x.clone()
    x_fb[83, :] = -1.0
    x_fb[83, :800] = 5.0
    _, ok_fb = Sim(KF.qsa_dec_front_sel_v4_nosb_768_probe)[2](x_fb, gid)
    assert float(ok_fb[83, 0]) == 0.0 and int((ok_fb == 0.0).sum()) == 1
    cand_fb = Sim(KF.qsa_dec_front_sel_v4_nosb_768)[2](x_fb, gid)
    cand_leg = Sim(KF.qsa_dec_front_sel_v4_nosb_576_legacy)[2](x_fb, gid)
    lv_fb, li_fb = _today_radix(x_fb)
    lg_fb = FP.lgid_of(li_fb, shard)
    assert FP.cand_set_bad(cand_fb, lv_fb, lg_fb) == (None, None)
    assert FP.cand_set_bad(cand_leg, lv_fb, lg_fb) == (None, None)

    # Non-8-multiple Rp (R=40 -> Rp=20 = 2 full tiles + 4 tail rows): fallback on both tile 1 (row 10) & tail (row 39)
    x40 = x[:40].clone()
    x40[10, :] = -1.0
    x40[10, :800] = 5.0
    x40[39, :] = -1.0
    x40[39, :800] = 5.0
    cand40 = Sim(KF.qsa_dec_front_sel_v4_nosb_768)[2](x40, gid)
    lv40, li40 = _today_radix(x40)
    assert FP.cand_set_bad(cand40, lv40, FP.lgid_of(li40, shard)) == (None, None)


@pytest.mark.parametrize("R", [96, 128])
def test_ks_v4_r96_r128_bit_exact_sim(R):
    """GO #3: Single-pass Radix-3 `K_S` V4 (`qsa_dec_count_emit_v4_fori`, `v4_flat`, `v4_fori_force_gid`) at
    `R=96` (`RP=48`) and `R=128` (`RP=64`) is 100% bit-exact vs `K_S` V3 (`qsa_dec_count_emit_compact`) and
    `qsa_sharded.count_threshold` on hard FP32 edge keys, asymmetric ties, and tie-free batches."""
    C, NL, K = 16384, 2048, SH.K_SEL
    g = torch.Generator().manual_seed(1400 + R)
    vals = [torch.randn(R, K, generator=g) * 5.0 for _ in (0, 1)]
    ids = [torch.stack([torch.randperm(NL, generator=g)[:K] for _ in range(R)]).to(torch.int32) for _ in (0, 1)]
    # Prog 0: tie-free extreme values, all-NEG, positive & negative subnormals
    vals[0][0] = torch.linspace(-1e29, -1e20, K, dtype=torch.float32)
    vals[1][0] = torch.linspace(-5e28, -2e20, K, dtype=torch.float32)
    vals[0][1] = torch.linspace(1e20, 1e35, K, dtype=torch.float32)
    vals[1][1] = torch.linspace(2e20, 5e34, K, dtype=torch.float32)
    vals[0][2] = torch.full((K,), Q._NEG, dtype=torch.float32)
    vals[1][2] = torch.full((K,), Q._NEG, dtype=torch.float32)
    vals[0][3] = torch.linspace(1e-42, 1e-36, K, dtype=torch.float32)
    vals[1][3] = torch.linspace(-1e-36, -1e-42, K, dtype=torch.float32)
    vals[0][4] = torch.linspace(-1e-36, -1e-42, K, dtype=torch.float32)
    vals[1][4] = torch.linspace(-2e-36, -3e-42, K, dtype=torch.float32)
    # Prog 1: hard ties (asymmetric LNC2 reg_tie=0 vs reg_tie=1)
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
    pos[0], pos[r_p1] = 0, 100
    ks_v3 = Sim(KF.qsa_dec_count_emit_compact)
    ks_v4 = Sim(KF.qsa_dec_count_emit_v4_fori)
    ks_v4f = Sim(KF.qsa_dec_count_emit_v4_flat)
    ks_v4g = Sim(KF.qsa_dec_count_emit_v4_fori_force_gid)

    for s in (0, 1):
        gid = SH.gid_table(NL, s)
        g3, v3 = ks_v3[2](cands[s], allc, pos, gid)
        g4, v4 = ks_v4[2](cands[s], allc, pos, gid)
        g4f, v4f = ks_v4f[2](cands[s], allc, pos, gid)
        g4g, v4g = ks_v4g[2](cands[s], allc, pos, gid)
        assert torch.equal(g4, g3) and _bits_equal(v4, v3), (R, s, "v4_fori vs v3")
        assert torch.equal(g4f, g3) and _bits_equal(v4f, v3), (R, s, "v4_flat vs v3")
        assert torch.equal(g4g, g3) and _bits_equal(v4g, v3), (R, s, "v4_force_gid vs v3")

    # Also verify pure tie-free batch (0-trip `body_gid` on both LNC2 programs!)
    vals_tf = [torch.randn(R, K, generator=g) * 5.0 for _ in (0, 1)]
    cands_tf = [torch.stack([vals_tf[s], FP.lgid_of(ids[s], s)], 0) for s in (0, 1)]
    allc_tf = torch.cat(cands_tf, 0)
    gid0 = SH.gid_table(NL, 0)
    g3_tf, v3_tf = ks_v3[2](cands_tf[0], allc_tf, pos, gid0)
    g4_tf, v4_tf = ks_v4[2](cands_tf[0], allc_tf, pos, gid0)
    assert torch.equal(g4_tf, g3_tf) and _bits_equal(v4_tf, v3_tf), (R, "tie-free")


def test_go1_go3_routing():
    """The served K_F entries (paged V4 nosb_768; contiguous: `te_id` for an FP8 or unspecified comp_slot, the
    ScalarE-cast entry for BF16) and K_S' V4 up to 128 rows."""
    assert FP.select_kf_kernel_name(4) == "qsa_dec_front_l4_v4_nosb_768"
    assert FP.select_kf_contig_kernel_name(4) == "qsa_dec_front_contig_te_l4_768"
    assert FP.select_kf_contig_kernel_name(4, comp_dtype=torch.float8_e4m3fn) == "qsa_dec_front_contig_te_l4_768"
    assert FP.select_kf_contig_kernel_name(4, comp_dtype=torch.bfloat16) == "qsa_dec_front_contig_l4"
    assert FP.select_kf_contig_kernel_name(1, comp_dtype=torch.bfloat16) == "qsa_dec_front_contig_l1"
    for L in (5, 4, 3, 1):
        for dt, want in ((None, f"qsa_dec_front_contig_te_l{L}_768"), (torch.bfloat16, f"qsa_dec_front_contig_l{L}")):
            assert FP.select_kf_contig_kernel_name(L, comp_dtype=dt) == want and want in FP.CONTIG_ENTRIES
            got = FP.select_kf_contig_kernel_name(L, dbg=True, comp_dtype=dt)
            assert got == f"{want}_dbg" and got in FP.CONTIG_ENTRIES
    assert FP.select_ks_kernel_name(96) == "qsa_dec_count_emit_v4_fori"
    assert FP.select_ks_kernel_name(128) == "qsa_dec_count_emit_v4_fori"
    assert FP.select_ks_kernel_name(160) == "qsa_dec_count_emit_compact"


# ------------------------------------------------------------------------------------------ wrapper end to end
class _Group:
    def __init__(self, n):
        self.n, self.bar, self.buf = n, threading.Barrier(n), [None] * n

    def all_gather(self, s, x):
        self.buf[s] = x
        self.bar.wait()
        out = torch.cat([self.buf[i] for i in range(self.n)], 0)
        self.bar.wait()
        return out


def _run2(fn):
    g, res, err = _Group(2), {}, []

    def run(s):
        try:
            res[s] = fn(s, lambda x: g.all_gather(s, x))
        except BaseException as e:  # noqa: BLE001
            err.append(e)
            g.bar.abort()

    th = [threading.Thread(target=run, args=(s,)) for s in (0, 1)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    if err:
        raise err[0]
    return [res[0], res[1]]


@pytest.mark.parametrize("R,L", [(12, 3), (4, 1)])
def test_decode_front_pd_end_to_end(R, L, monkeypatch):
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_qsa_sharded import random_qsa_weights

    monkeypatch.setattr(FP, "_KERNELS", {n: Sim(getattr(KF, n)) for n in FP.ENTRIES})
    monkeypatch.setattr(SH, "_DECODE_NKI", {"scores": Sim(DK.qsa_decode_scores), "topkv": Sim(qsa_topk512v),
                                            "attn": Sim(DK.qsa_decode_attn)})
    monkeypatch.setattr(SH, "_COUNT_NKI", {b: Sim(KC.KERNELS[b]) for b in SH.NKI_GID_BITS})
    C, nblk = 16384, 600
    w = random_qsa_weights(seed=2)
    ranks = [Q.shard_qsa_weights(w, r, 4) for r in range(2)]
    tab = Q.make_rope_table(C + 64)
    q_, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=9, cls=("gauss", "ties", "few", "pad"))
    x = (torch.randn(R, 2560, generator=torch.Generator().manual_seed(4)) * 0.5).to(torch.bfloat16)
    caches = []
    for s in (0, 1):
        c = Q.new_cache(nblk, 1)
        c["comp"].copy_(_pool(nblk, seed=11 + s))
        raw = torch.randn(c["raw"].shape, generator=torch.Generator().manual_seed(20 + s))
        c["raw"].copy_(raw.to(c["raw"].dtype))
        caches.append(c)
    lbts = [lbt, torch.roll(lbt, 3, dims=1)]

    def run(fused):
        def body(s, ag):
            cache = {k: v.clone() for k, v in caches[s].items()}
            args = (x, ranks[s], cache, tab, pos, lbts[s], torch.tensor([s]))
            kw = dict(ag=ag, gid_tab=SH.gid_table(C // 8 * 2, s))
            if fused:
                return FP.decode_front_pd(*args, **kw)
            return SH.decode_front(*args, **kw, select_impl="radix", scores_impl="nki", attn_impl="nki_fast")
        return _run2(body)

    new, old = run(True), run(False)
    for s in (0, 1):
        for a, b, what in zip(new[s][:2], old[s][:2], ("q", "gate")):
            assert a.shape == b.shape and a.dtype == b.dtype, (what, a.shape, b.shape, a.dtype, b.dtype)
            assert _bits_equal(a, b), (s, what)
        assert new[s][2].shape == old[s][2].shape and new[s][3].shape == old[s][3].shape
        assert new[s][3].dtype == torch.bfloat16
        _assert_compacted(new[s][2], new[s][3], old[s][2], old[s][3], order_sensitive=False)
        q12 = torch.randn(R, 12, Q.HEAD_DIM, generator=torch.Generator().manual_seed(30 + s)).to(torch.bfloat16)
        c_attn = Q.new_cache(nblk, 1)
        SH._fill_pools(c_attn, names=("k", "v"))
        mc, lc, oc = SH.decode_partials_nki(q12, c_attn, lbts[s], new[s][2], new[s][3], attn_impl="nki_fast")
        mu, lu, ou = SH.decode_partials_nki(q12, c_attn, lbts[s], old[s][2], old[s][3], attn_impl="nki_fast")
        ok = lu > 0
        assert torch.equal(lc > 0, ok)
        if bool(ok.any()):
            assert float((mc - mu)[ok].abs().max()) <= 1e-5
            assert float(((lc - lu) / lu.clamp_min(1e-30))[ok].abs().max()) <= 1e-5
            nc = oc / lc.clamp_min(1e-30)[..., None]
            nu = ou / lu.clamp_min(1e-30)[..., None]
            # Compacted (single-stage) vs uncompacted (multi-stage) differs only in BF16 P rounding (~1.1e-3;
            # m/l match <= 1e-5 above, and decode_self_test / POOL_CHECK_TOL use 2e-3).
            assert float((nc - nu)[ok].norm() / nu[ok].norm()) <= 2e-3


@pytest.mark.parametrize("rows", [48, 36])
def test_engine_self_test_b16_b12(rows, monkeypatch):
    """The engine's start-up check at B16 / B12 (Engine.decode_test_rows: max bucket x 3): `decode_self_test` at
    kv_shards 2 on the simulated kernels, the attention partials on seeded draws at `rows` rows and the fused front
    (`front_pd_self_test`: verify rows `rows` at L = 3, MTP pass-2 rows `rows` / 3 at L = 1) bitwise against today's
    chain, on one layer's empty pools (left zero)."""
    monkeypatch.setattr(FP, "_KERNELS", {n: Sim(getattr(KF, n)) for n in FP.ENTRIES})
    monkeypatch.setattr(SH, "_DECODE_NKI", {"scores": Sim(DK.qsa_decode_scores), "topkv": Sim(qsa_topk512v),
                                            "attn": Sim(DK.qsa_decode_attn)})
    monkeypatch.setattr(SH, "_COUNT_NKI", {b: Sim(KC.KERNELS[b]) for b in SH.NKI_GID_BITS})
    monkeypatch.setattr(Q, "_RADIX", Q._RADIX or object())
    pools = Q.new_cache(300, 1)
    stats = SH.decode_self_test("cpu", 2048, rows=rows, log=lambda *a: None, cache=pools, draws=2,
                                attn_impl="nki_fast", scores_impl="fused_pd_v4")
    assert stats["attn_draws"] == 2 + len(SH.ATTN_REGRESSION) and stats["attn_draws_rel"] <= 2e-3
    fp = stats["front_pd"]
    for R in (rows, rows // 3):
        for s in (0, 1):
            assert all(v is None for v in fp[f"R{R}_s{s}"].values()), (R, s, fp)
    assert not any(bool(t.any()) for t in pools.values())


@pytest.mark.parametrize("R,L", [(12, 3)])
def test_decode_front_delegates(R, L, monkeypatch):
    """`decode_front(..., scores_impl="fused_pd_v4")` is this module's `decode_front_pd` and "fused_pd" origin/main's
    (`qsa_decode_front_pd_main`, no comp_slots / split / fused write: it raises on them) (the engine's switch)."""
    calls, main_calls = [], []
    monkeypatch.setattr(SH._FPD, "decode_front_pd", lambda *a, **k: calls.append((len(a), sorted(k))) or "pd")
    monkeypatch.setattr(SH._FPD_MAIN, "decode_front_pd", lambda *a, **k: main_calls.append((len(a), sorted(k))) or "m")
    out = SH.decode_front(*([None] * 7), ag="ag", gid_tab="gid", select_impl="radix", scores_impl="fused_pd_v4")
    assert out == "pd" and calls == [(7, ["ag", "comp_slots", "gid_tab", "inst", "write_impl"])]
    out = SH.decode_front(*([None] * 7), ag="ag", gid_tab="gid", select_impl="radix", scores_impl="fused_pd", inst=1)
    assert out == "m" and main_calls == [(7, ["ag", "gid_tab"])]
    for bad in (dict(comp_slots="cs"), dict(write_impl="fused"), dict(split=("t", "a"))):
        with pytest.raises(ValueError, match="origin/main's front"):
            SH.decode_front(*([None] * 7), ag="ag", gid_tab="gid", select_impl="radix", scores_impl="fused_pd", **bad)
    assert len(main_calls) == 1 and SH.FUSED_FRONTS == ("fused_pd", "fused_pd_v4")


def test_config_fused_pd():
    """qsa_decode_scores "fused_pd_v4" (the 200M pools' front, with the Q3.2_fast attention and the fused write that
    mirrors its comp_slot pools): its row table (B12 / B16 verify included). origin/main's front ("fused_pd"):
    test_qsa_front_pd_main.py."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    kw = PROFILES["PD_DECODE_8C"].engine_kwargs()
    imp = dict(kw["impls"], qsa_decode_scores="fused_pd_v4", qsa_decode_attn="nki_fast", qsa_decode_write="fused",
               qsa_proj="packed")
    cfg = EngineConfig(**dict(kw, impls=imp))
    assert cfg.sharded_decode_kernels
    for b in ((8, 10), (4,), (12, 16), (4, 8, 12, 16)):
        EngineConfig(**{**kw, "impls": imp, "decode_buckets": b})
    for bad in (dict(decode_buckets=(20,)), dict(decode_buckets=(6,)),
                dict(impls=dict(imp, qsa_decode_attn="torch_sparse")),
                dict(impls=dict(imp, qsa_decode_attn="nki")),  # origin/main's attention kernel set
                dict(impls=dict(imp, qsa_decode_write="torch")),  # the comp_slot pools without their mirror
                dict(context_buckets=(16384, 98304))):
        with pytest.raises(ValueError):
            EngineConfig(**{**kw, "impls": imp, **bad})


# ------------------------------------------------------------------------------------------ CPU
def test_rows_per_seq():
    rows = (12, 24, 30, 36, 48, 4, 8, 10, 16)
    try:
        assert [FP.rows_per_seq(r) for r in rows] == [1, 1, 3, 3, 3, 1, 1, 1, 1]  # static: 12, 24 in L1 -> L = 1
        for r in (6, 14, 18):
            with pytest.raises(ValueError):
                FP.rows_per_seq(r)
        assert set(FP.ROWS_L3) & set(FP.ROWS_L1) == {12, 24}
        FP.configure_rows((4, 8), 3)          # no B12: B4's verify keeps L = 3
        assert [FP.rows_per_seq(r) for r in rows] == [3, 3, 3, 3, 3, 1, 1, 1, 1]
        FP.configure_rows((4, 8, 12, 16), 3)  # B4 verify and B12 pass 2 share 12 rows: L = 1 (exact for both)
        assert [FP.rows_per_seq(r) for r in rows] == [1, 3, 3, 3, 3, 1, 1, 1, 1]
        FP.configure_rows((12, 16), 3)
        assert FP.rows_per_seq(12) == 1 and FP.rows_per_seq(48) == 3
    finally:
        FP.configure_rows(None, None)


def test_gid_maps():
    li = torch.arange(32768, dtype=torch.int32)
    for s in (0, 1):
        g = FP.lgid_of(li, s)
        assert torch.equal(g.long(), SH.local_group_ids(32768, torch.tensor([s]), "cpu"))
        assert torch.equal(FP.local_of(g).long(), li.long())
        assert torch.equal(SH.gid_to_local(g)[0], li.long())


def test_source_hash_qualnames():
    h = FP.source_hash()
    assert re.fullmatch(r"[0-9a-f]{10}", h)
    if FP._KERNELS:
        assert all(getattr(KF, n).__qualname__ == f"{n}_{h}" for n in FP.ENTRIES)


def test_seq_inputs_layout():
    q, lbt, pos = FP.seq_inputs(24, 3, 16384, 300, seed=1)
    for b in range(8):
        assert all(torch.equal(lbt[3 * b], lbt[3 * b + j]) for j in (1, 2))
    assert int(pos.max()) < 16384 and int(pos.min()) >= 0
    assert bool((lbt[18:21] == 1).all()) and bool((pos[18:21] == 0).all())      # the padding sequence (class 6)


# ------------------------------------------------------------------------------------------ neuronx-cc
def _compile(fn, args, tmp_path, monkeypatch, sim=False):
    from nki.framework.compiled import StandaloneKernel

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.chdir(tmp_path)
    kw = {} if sim else {"_executor": lambda *a, **k: None}
    k = nki.jit(fn)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=sim, artifacts_dir=str(tmp_path),
                                 **kw)
    out = k[2](*[_np(a) for a in args])
    stats = tmp_path / "nc00/sg00/instruction_stats.txt"
    assert stats.is_file(), sorted(p.name for p in tmp_path.rglob("*"))[:40]
    mlir = (tmp_path / "module.mlir").read_text()
    assert mlir.count("oob_is_err=false") == 0, f"{fn.__name__}: {mlir.count('oob_is_err=false')} DMAs skip OOB"
    assert mlir.count("oob_is_err=true") > 0, fn.__name__
    return out, _opcounts(stats.read_text())


def _opcounts(text):
    out = {}
    for name, n in re.findall(r"│\s*([A-Z_0-9()x]+)\s*│\s*(\d+)\s*│", text):
        out[name] = out.get(name, 0) + int(n)
    return out


def _kf_args(R, C, seed=0, comp_dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    NLB = C // SH.TOK_PER_SB
    return [torch.randn(R, 4, 128, generator=g).to(torch.bfloat16),
            torch.zeros(NB_ENGINE, 8, 128, dtype=comp_dtype),
            torch.randint(2, NB_ENGINE, (R, NLB), generator=g, dtype=torch.int32), SH.gid_table(32768, 1),
            torch.randint(0, C, (R,), generator=g).to(torch.int32)]


def test_kf_static_sdk233_invariants():
    """Pure-CPU AST audit of K_F in `qsa_decode_front_pd_nki.py` for SDK 2.33 safety rules."""
    import ast
    from pathlib import Path

    src = Path(KF.__file__).read_text()
    kf_src = src.split("def qsa_dec_count_emit(", 1)[0]
    assert "oob_mode.skip" not in kf_src
    tree = ast.parse(kf_src)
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
    # Verify every nc_n_gather in K_F uses full P = 128 un-sliced buffers (B02 safe)
    gathers = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr == "nc_n_gather"]
    assert len(gathers) == 3, f"expected 3 B02-safe nc_n_gather calls in K_F, found {len(gathers)}"
    for g in gathers:
        kw = {k.arg: k.value for k in g.keywords}
        assert not isinstance(kw["dst"], ast.Subscript), f"sliced dst in nc_n_gather at L{g.lineno} (B02!)"
        assert not isinstance(kw["data"], ast.Subscript), f"sliced data in nc_n_gather at L{g.lineno} (B02!)"


def test_go1_go3_static_sdk233_invariants():
    """Full-module AST audit of `qsa_decode_front_pd_nki.py` and `qsa_front_scores_contig_nki.py` (SDK 2.33)."""
    import ast
    from pathlib import Path

    BIT_OPS = {"bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift"}
    ARITH_OPS = {"add", "subtract", "multiply", "maximum", "minimum", "equal", "not_equal", "less", "less_equal",
                 "greater", "greater_equal"}
    for mod in (KF, KFC):
        src = Path(mod.__file__).read_text()
        assert "oob_mode.skip" not in src, mod.__name__
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            fn = node.func.attr
            kw = {k.arg: k.value for k in node.keywords}
            if fn in ("tensor_scalar", "scalar_tensor_tensor") and "op0" in kw and "op1" in kw:
                o0 = kw["op0"].attr if isinstance(kw["op0"], ast.Attribute) else ""
                o1 = kw["op1"].attr if isinstance(kw["op1"], ast.Attribute) else ""
                assert not ((o0 in BIT_OPS and o1 in ARITH_OPS) or (o0 in ARITH_OPS and o1 in BIT_OPS)), (
                    f"{mod.__name__} L{node.lineno}: mixed arith+bitwise {o0}, {o1}"
                )
            if "dst" in kw and isinstance(kw["dst"], ast.Call) and isinstance(kw["dst"].func, ast.Attribute):
                assert kw["dst"].func.attr != "view", f"{mod.__name__} L{node.lineno}: .view() on dst="
    # B03: every registered entry in ENTRIES and CONTIG_ENTRIES is a distinct top-level function
    kf_fns = [getattr(KF, n) for n in FP.ENTRIES]
    kfc_fns = [getattr(KFC, n) for n in FP.CONTIG_ENTRIES]
    assert len({id(f) for f in kf_fns}) == len(FP.ENTRIES)
    assert len({id(f) for f in kfc_fns}) == len(FP.CONTIG_ENTRIES)


@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize("name,R,C", [
    ("qsa_dec_front_contig_l4", 96, 131072),
    ("qsa_dec_front_contig_l4", 96, 262144),
    ("qsa_dec_front_contig_l4_640", 96, 262144),
    ("qsa_dec_front_contig_l4_576", 96, 262144),
    ("qsa_dec_front_contig_l4_576_legacy", 96, 262144),
    ("qsa_dec_front_contig_l1", 24, 262144),
])
def test_kf_contig_go1_compiles_fp8(name, R, C, tmp_path, monkeypatch):
    L = 1 if "_l1" in name else 4
    NLB = C // SH.TOK_PER_SB
    NL = NLB * SH.GPB
    nseq = R // L
    args = [
        torch.randn(R, 4, 128).to(torch.bfloat16),
        torch.zeros(nseq + 2, NLB, 8, 128, dtype=torch.float8_e4m3fn),
        torch.arange(1, nseq + 1, dtype=torch.int32),
        SH.gid_table(NL, 1),
        torch.randint(0, C, (R,), dtype=torch.int32),
    ]
    _compile(getattr(KFC, name), args, tmp_path, monkeypatch)


@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize(
    "name",
    list(KFC.SCORES_XRAY_ABLATIONS) + list(KFC.SCORES_OPT_CANDIDATES_L4) + list(KFC.SCORES_OPT_CANDIDATES_L1),
)
def test_scores_xray_compiles_262k_fp8(name, tmp_path, monkeypatch):
    """Verify all C=262k X-Ray ablations & opt candidates compile cleanly on neuronx-cc with zero oob_is_err=false
    and satisfy Rule D1 live-sink opcount invariants (no DCE of DMA / cast / transpose / matmul)."""
    C = 262144
    L = 1 if "_l1_" in name else 4
    R = 24 if L == 1 else 96
    NLB = C // SH.TOK_PER_SB
    NL = NLB * SH.GPB
    nseq = R // L
    args = [
        torch.randn(R, 4, 128).to(torch.bfloat16),
        torch.zeros(nseq + 2, NLB, 8, 128, dtype=torch.float8_e4m3fn),
        torch.arange(1, nseq + 1, dtype=torch.int32),
        SH.gid_table(NL, 1),
        torch.randint(0, C, (R,), dtype=torch.int32),
    ]
    _, ops = _compile(getattr(KFC, name), args, tmp_path, monkeypatch)
    if "_xray_dma_" in name or name.endswith(("_xray_cast_act", "_xray_cast_vec")):
        assert ops.get("MATMUL", 0) == 0, (name, ops)
    elif name.endswith("_xray_cast_t"):
        assert sum(ops.values()) >= 3072, (name, ops)
    else:
        assert ops.get("MATMUL", 0) >= 3072, (name, ops)


@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize(
    "name",
    ["qsa_dec_front_contig_l4_xray_te_id_only", "qsa_dec_front_contig_l4_xray_te_id_noepi"]
    + list(KFC.SCORES_TE_GUARANTEED_L4)
    + list(KFC.SCORES_TE_GUARANTEED_L1)
    + list(KFC.SCORES_TE_SWEEP_GUARANTEED_L4)
    + list(KFC.SCORES_TE_SWEEP_GUARANTEED_L1)
    + list(KFC.SCORES_TE_POLISH_L4)
    + list(KFC.SCORES_TE_POLISH_L1),
)
def test_scores_te_id_compiles_262k_fp8(name, tmp_path, monkeypatch):
    """Verify guaranteed TensorE `te_id` & `alt_cast_clean` compile cleanly at C=262,144 FP8 (zero oob_is_err=false)."""
    C = 262144
    L = 1 if "_l1_" in name else 4
    R = 24 if L == 1 else 96
    NLB = C // SH.TOK_PER_SB
    NL = NLB * SH.GPB
    nseq = R // L
    args = [
        torch.randn(R, 4, 128).to(torch.bfloat16),
        torch.zeros(nseq + 2, NLB, 8, 128, dtype=torch.float8_e4m3fn),
        torch.arange(1, nseq + 1, dtype=torch.int32),
        SH.gid_table(NL, 1),
        torch.randint(0, C, (R,), dtype=torch.int32),
    ]
    _, ops = _compile(getattr(KFC, name), args, tmp_path, monkeypatch)
    if "_scores_te_id_" in name or name.endswith("_xray_te_id_noepi"):
        assert ops.get("MATMUL", 0) >= 6144, (name, ops)
    else:
        assert ops.get("MATMUL", 0) >= 3072, (name, ops)


@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize("name,R,C", [
    ("qsa_dec_front_contig_te_l4_768", 96, 16384),
    ("qsa_dec_front_contig_te_l4_768", 96, 262144),
    ("qsa_dec_front_contig_te_l4_640", 96, 262144),
    ("qsa_dec_front_contig_te_l4_576", 96, 262144),
    ("qsa_dec_front_contig_te_l1_768", 24, 16384),
    ("qsa_dec_front_contig_te_l1_768", 24, 262144),
    ("qsa_dec_front_contig_te_l5_768", 80, 262144),
    ("qsa_dec_front_contig_te_l3_768", 72, 262144),
])
def test_kf_te_id_compiles_fp8(name, R, C, tmp_path, monkeypatch):
    """Verify full production `te_id` K_F entries compile cleanly on neuronx-cc (16k & 262k FP8, 0 oob_is_err=false)."""
    m = re.search(r"_l([1345])_", name)
    assert m is not None, name
    L = int(m.group(1))
    NLB = C // SH.TOK_PER_SB
    NL = NLB * SH.GPB
    nseq = R // L
    args = [
        torch.randn(R, 4, 128).to(torch.bfloat16),
        torch.zeros(nseq + 2, NLB, 8, 128, dtype=torch.float8_e4m3fn),
        torch.arange(1, nseq + 1, dtype=torch.int32),
        SH.gid_table(NL, 1),
        torch.randint(0, C, (R,), dtype=torch.int32),
    ]
    _compile(getattr(KFC, name), args, tmp_path, monkeypatch)


@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize("name", ["qsa_dec_count_emit_v4_fori", "qsa_dec_count_emit_v4_flat"])
@pytest.mark.parametrize("R", [64, 96, 128])
def test_ks_v4_go3_compiles(name, R, tmp_path, monkeypatch):
    cand = torch.randn(2, R, 512)
    _compile(getattr(KF, name), [cand, torch.cat([cand, cand]), torch.randint(0, 262144, (R,)).to(torch.int32),
                                 SH.gid_table(32768, 1)], tmp_path, monkeypatch)


@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize("name,R,C", [("qsa_dec_front_l4", 32, 131072), ("qsa_dec_front_l4", 64, 131072),
                                      ("qsa_dec_front_l4", 64, 262144), ("qsa_dec_front_l4", 96, 262144),
                                      ("qsa_dec_front_l1", 16, 131072), ("qsa_dec_front_l1", 16, 262144)])
def test_kf_compiles_fp8(name, R, C, tmp_path, monkeypatch):
    _compile(getattr(KF, name), _kf_args(R, C, comp_dtype=torch.float8_e4m3fn), tmp_path, monkeypatch)


@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize("name,R,C", [("qsa_dec_front_l3", 24, 131072), ("qsa_dec_front_l3", 24, 262144),
                                      ("qsa_dec_front_l3", 30, 262144), ("qsa_dec_front_l3", 12, 16384),
                                      ("qsa_dec_front_l1", 8, 262144), ("qsa_dec_front_l1", 10, 131072),
                                      ("qsa_dec_front_l3_dbg", 24, 262144), ("qsa_dec_front_l1_dbg", 8, 262144),
                                      ("qsa_dec_front_l3", 48, 262144), ("qsa_dec_front_l3", 36, 131072),
                                      ("qsa_dec_front_l3_dbg", 48, 262144), ("qsa_dec_front_l1", 16, 262144),
                                      ("qsa_dec_front_l1", 12, 131072), ("qsa_dec_front_l4", 64, 262144),
                                      ("qsa_dec_front_l4", 96, 262144), ("qsa_dec_front_l4", 128, 262144),
                                      ("qsa_dec_front_l5", 80, 262144)])
def test_kf_compiles(name, R, C, tmp_path, monkeypatch):
    _compile(getattr(KF, name), _kf_args(R, C), tmp_path, monkeypatch)


@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize("name", ["qsa_dec_count_emit", "qsa_dec_count_emit_compact"])
@pytest.mark.parametrize("R", [24, 30, 8, 4, 36, 48, 12, 16, 64, 72, 80, 96, 128])
def test_ks_compiles(name, R, tmp_path, monkeypatch):
    cand = torch.randn(2, R, 512)
    _compile(getattr(KF, name), [cand, torch.cat([cand, cand]), torch.randint(0, 262144, (R,)).to(torch.int32),
                                 SH.gid_table(32768, 1)], tmp_path, monkeypatch)


@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize("R", [16, 64, 96])
def test_ks_force_gid_compiles(R, tmp_path, monkeypatch):
    cand = torch.randn(2, R, 512)
    _compile(KF.qsa_dec_count_emit_compact_force_gid,
             [cand, torch.cat([cand, cand]), torch.randint(0, 262144, (R,)).to(torch.int32),
              SH.gid_table(32768, 1)], tmp_path, monkeypatch)


@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
def test_ablations_add_up(tmp_path, monkeypatch):
    """Rule D1: the scores-only (N1a) and select-only (N1b) ablations together issue the full K_F's compute
    instructions (each writes a live sink, so the compiler drops none of its half)."""
    R, C = 24, 131072
    args = _kf_args(R, C)
    counts = {}
    for name, a in (("qsa_dec_front_l3", args), ("qsa_dec_front_l3_scores", args),
                    ("qsa_dec_front_sel", [torch.randn(R, C // 8), args[3]])):
        d = tmp_path / name
        d.mkdir()
        counts[name] = _compile(getattr(KF, name), a, d, monkeypatch)[1]
    full, sc, sel = (counts[n] for n in ("qsa_dec_front_l3", "qsa_dec_front_l3_scores", "qsa_dec_front_sel"))
    for op in ("MATMUL", "TENSOR_TENSOR", "TENSOR_SCALAR", "TENSOR_REDUCE", "COPY", "CAST"):
        assert sc.get(op, 0) + sel.get(op, 0) == full.get(op, 0), (op, sc.get(op), sel.get(op), full.get(op))
    assert sc["MATMUL"] >= 1024 and sel["MATMUL"] > 0


@pytest.mark.skipif(not NEURONX_CC, reason="needs neuronx-cc (task image)")
@pytest.mark.parametrize("R,L", [(24, 3), (8, 1)])
def test_birsim_vs_today(R, L, tmp_path, monkeypatch):
    """BIRSim (the compiled instruction stream) of K_F / K_S vs BIRSim of today's three kernels, 16k, shard 1."""
    C, nblk, shard = 16384, 300, 1
    comp = _pool(nblk)
    q, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=2)
    NL = lbt.shape[1] * SH.GPB
    gid = SH.gid_table(32768, shard)
    n = iter(range(100))

    def bir(fn, args):
        d = tmp_path / f"b{next(n)}"
        d.mkdir()
        return _compile(fn, args, d, monkeypatch, sim=True)[0]

    cand, masked = (_t(o) for o in bir(KF.KF_DBG_ENTRIES[L], [q, comp, lbt, gid, pos.to(torch.int32)]))
    want = _t(bir(DK.qsa_decode_scores, list(SH.decode_scores_args(q, comp, lbt, pos, gid[:NL]))))
    assert _bits_equal(masked, want)
    Rp = SH.radix_launch_rows(R)
    x = want if Rp == R else torch.cat([want, want[:1].expand(Rp - R, -1)], 0)
    idx, val = (_t(o)[:R] for o in bir(qsa_topk512v, [x.contiguous()]))
    assert FP.cand_set_bad(cand, val, FP.lgid_of(idx, shard)) == (None, None)
    groups, vmask = (_t(o) for o in bir(KF.qsa_dec_count_emit, [cand, torch.cat([cand, cand]), pos.to(torch.int32),
                                                                 gid]))
    gs, vs = SH.select_masked4(want.view(R, 1, NL), pos.view(R, 1), torch.tensor([shard]),
                               lambda x, k: (val.view(R, 1, -1), idx.view(R, 1, -1)), SH._ag_repeat,
                               SH.count_threshold)
    assert FP.sel_set_bad(groups, vmask, gs, vs) == (None, None)
