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
@pytest.mark.parametrize("compact", [False, True])
def test_decode_front_pd_end_to_end(R, L, compact, monkeypatch):
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_qsa_sharded import random_qsa_weights

    monkeypatch.setenv(FP.KS_COMPACT_ENV, "1" if compact else "0")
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
            return SH.decode_front(*args, **kw, select_impl="radix", scores_impl="nki")
        return _run2(body)

    new, old = run(True), run(False)
    for s in (0, 1):
        for a, b, what in zip(new[s][:2], old[s][:2], ("q", "gate")):
            assert a.shape == b.shape and a.dtype == b.dtype, (what, a.shape, b.shape, a.dtype, b.dtype)
            assert _bits_equal(a, b), (s, what)
        assert new[s][2].shape == old[s][2].shape and new[s][3].shape == old[s][3].shape
        assert new[s][3].dtype == torch.bfloat16
        if not compact:
            assert FP.sel_set_bad(new[s][2], new[s][3], old[s][2], old[s][3]) == (None, None), s
        else:
            _assert_compacted(new[s][2], new[s][3], old[s][2], old[s][3], order_sensitive=False)
            q12 = torch.randn(R, 12, Q.HEAD_DIM, generator=torch.Generator().manual_seed(30 + s)).to(torch.bfloat16)
            c_attn = Q.new_cache(nblk, 1)
            SH._fill_pools(c_attn, names=("k", "v"))
            mc, lc, oc = SH.decode_partials_nki(q12, c_attn, lbts[s], new[s][2], new[s][3])
            mu, lu, ou = SH.decode_partials_nki(q12, c_attn, lbts[s], old[s][2], old[s][3])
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
    stats = SH.decode_self_test("cpu", 2048, rows=rows, log=lambda *a: None, cache=pools, draws=2)
    assert stats["attn_draws"] == 2 + len(SH.ATTN_REGRESSION) and stats["attn_draws_rel"] <= 2e-3
    fp = stats["front_pd"]
    for R in (rows, rows // 3):
        for s in (0, 1):
            assert all(v is None for v in fp[f"R{R}_s{s}"].values()), (R, s, fp)
    assert not any(bool(t.any()) for t in pools.values())


@pytest.mark.parametrize("R,L", [(12, 3)])
def test_decode_front_delegates(R, L, monkeypatch):
    """`decode_front(..., scores_impl="fused_pd")` is `decode_front_pd` (the engine's switch)."""
    calls = []
    monkeypatch.setattr(SH._FPD, "decode_front_pd", lambda *a, **k: calls.append((len(a), sorted(k))) or "pd")
    out = SH.decode_front(*([None] * 7), ag="ag", gid_tab="gid", select_impl="radix", scores_impl="fused_pd")
    assert out == "pd" and calls == [(7, ["ag", "gid_tab"])]


def test_config_fused_pd():
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    kw = PROFILES["PD_DECODE_8C"].engine_kwargs()
    imp = dict(kw["impls"], qsa_decode_scores="fused_pd")
    cfg = EngineConfig(**dict(kw, impls=imp))
    assert cfg.sharded_decode_kernels
    for b in ((8, 10), (4,), (12, 16), (4, 8, 12, 16)):
        EngineConfig(**{**kw, "impls": imp, "decode_buckets": b})
    for bad in (dict(decode_buckets=(20,)), dict(decode_buckets=(6,)),
                dict(impls=dict(imp, qsa_decode_attn="torch_sparse")),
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
