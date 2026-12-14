"""The sharded QSA decode kernels (`ops/qsa_sharded_decode_nki.py`) and the select "radix" chain in the NKI CPU
simulator, at the engine's per-rank shapes (TP8, kv_shards 4: 3 Q heads, 12 per KV head, C / 16 local groups):

- `qsa_decode_scores` (`decode_masked_nki`) vs `qsa_sharded._mask4` of the torch fp32 scores: the same -1e30 mask,
  values within the fp32 summation-order bound of the dots (`scores_tolerance`), with exact score ties (repeated and
  all-zero comp blocks), rows with fewer than 512 visible groups and position 0, one and several 128-block chunks
  per partition, 1 .. 70 rows (padded launches, two launches past 64);
- the radix select kernel's values entry `qsa_topk512v`: the stable-sort set and x at its ids bit for bit (-0.0,
  denormals, -1e30, huge values, ties, partial tiles);
- the selection from masked values with the radix select kernel + the NKI counting threshold (`select_masked4`, 4
  shards in threads) has the same selected sets, open groups and tails as the CPU stable-sort reference on forced
  exact ties; the counting kernel at 16 / 32 rows and `count_threshold_nki`'s 32-row launches (64 rows) are bitwise
  `count_threshold`;
- `qsa_decode_attn` partials (m, l, o; `decode_partials_nki`, 2 .. 70 rows) vs `qsa_sharded._partial` over the
  torch-gathered slots, a row with no key on the rank (m = -1e29, l = o = 0), group rows past 2^16 and clamped ids;
  `attention_nki` (4 shards in threads, LSE merge) vs `attention` within BF16;
- `decode_self_test` on an engine's (empty) pools: passes on the simulated kernels and hands the pools back all zero;
  `_fill_pools` gives distinct rows, k != v, comp block 5 zero, and zeroes them again;
- the engine's decode knobs end to end (`AGENTX_2CHIP_IMPLS`: decode_front select "radix" + scores "nki", decode_back
  attn "nki") vs the ported path, at B = 1 and B = 16: the same selected token sets, per-rank y within BF16.

    python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_sharded_decode_nki.py -q
"""
from __future__ import annotations

import math
import os
import threading

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_count_nki as KC  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_decode_nki as DK  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_decode_select_nki import (  # noqa: E402
    qsa_topk512, qsa_topk512v, select_consts)
from merlin.serving.qwen3_8_flash_next.neuron.tests import qsa_harness as H  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_qsa_sharded import (  # noqa: E402
    GID_N, W, Setup, _attn_case, _decode_sets, _tie_rows, run_shards)

S = SH.KV_SHARDS


def _np(t):
    import ml_dtypes

    if t.dtype == torch.bfloat16:
        return t.float().numpy().astype(ml_dtypes.bfloat16)
    return t.contiguous().numpy()


_SIM_LOCK = threading.Lock()  # the simulator's backend is process-global: one simulated launch at a time


class Sim:
    """`wrap_nki(nki.jit(kernel))[grid](*torch tensors)` in the NKI CPU simulator (torch tensors out)."""

    def __init__(self, kernel):
        self.k = nki.simulate(nki.jit(kernel))

    def __getitem__(self, grid):
        def call(*args):
            with _SIM_LOCK:
                out = self.k[grid](*[_np(a) for a in args])
            if isinstance(out, (tuple, list)):
                return tuple(torch.from_numpy(np.ascontiguousarray(np.asarray(o))) for o in out)
            return torch.from_numpy(np.ascontiguousarray(np.asarray(out)))
        return call


_TOPKV_SIM = Sim(qsa_topk512v)


def _sim_radix_vi32(x, k):
    """`qsa_sharded._topk_radix_vi32` on the simulated values entry; its values must be x at its ids, bit for bit."""
    idx, val = _TOPKV_SIM[2](x.reshape(-1, x.shape[-1]).float().contiguous())
    idx, val = idx.reshape(*x.shape[:-1], k), val.reshape(*x.shape[:-1], k)
    want = torch.gather(x, -1, idx.long())
    assert torch.equal(val.view(torch.int32), want.view(torch.int32)), int((val != want).sum())
    return val, idx


@pytest.fixture
def sim_kernels(monkeypatch):
    monkeypatch.setattr(SH, "_DECODE_NKI", {"scores": Sim(DK.qsa_decode_scores), "attn": Sim(DK.qsa_decode_attn)})
    monkeypatch.setattr(SH, "_COUNT_NKI", {b: Sim(KC.KERNELS[b]) for b in SH.NKI_GID_BITS})


def _scores_case(B, C, seed, shard=1, nblk=300):
    g = torch.Generator().manual_seed(seed)
    NLB = C // SH.TOK_PER_SB
    comp = (torch.randn(nblk, SH.GPB, Q.IDX_DIM, generator=g) * 0.5).to(torch.bfloat16)
    comp[3] = 0                                                       # zero scores: the tie-eps order
    lbt = torch.randint(0, nblk, (B, NLB), generator=g, dtype=torch.int32)
    lbt[:, 1::5] = lbt[:, 0:1]                                        # repeated blocks: exact ties
    lbt[0] = 3
    q = torch.randn(B, Q.IDX_HEADS, Q.IDX_DIM, generator=g).to(torch.bfloat16)
    pos = torch.tensor([C - 1 - (r * 997) % 4096 for r in range(B)], dtype=torch.int64)
    pos[1 % B] = 100
    if B > 2:
        pos[2] = 0
    return q, comp, lbt, pos, SH.gid_table(C // 16, shard)


@pytest.mark.parametrize("B,C", [(1, 16384), (2, 16384), (5, 16384), (16, 16384), (8, 32768), (64, 16384),
                                 (70, 16384)])
def test_scores_kernel(sim_kernels, B, C):
    q, comp, lbt, pos, gid = _scores_case(B, C, seed=B + C)
    want = SH._mask4(Q.indexer_scores(q[:, None], Q.gather_context(comp, lbt)), pos.view(B, 1), gid)
    got = SH.decode_masked_nki(q, comp, lbt, pos, gid)
    assert got.shape == want.shape == (B, 1, C // 16)
    assert torch.equal(got == Q._NEG, want == Q._NEG)
    tol = SH.scores_tolerance(q, comp, lbt)                           # fp32 summation-order bound of the dots
    assert bool(((got - want).abs() <= tol).all()), float(((got - want).abs() - tol).max())
    zero_row = want[0, 0][want[0, 0] != Q._NEG]                       # all-zero scores: exactly -gid * 1e-30
    assert torch.equal(got[0, 0][want[0, 0] != Q._NEG], zero_row) and bool((zero_row <= 0).all())


def test_scores_kernel_column_chunks(sim_kernels, monkeypatch):
    """More local blocks than one launch holds (SCORES_MAX_NLB; kv_shards 2 at C 262k: 4,096 > 2,048) run as column
    chunks with their gid slices: bitwise the single launch's values, and the reference's within the dot bound."""
    B, C = 8, 32768
    q, comp, lbt, pos, gid = _scores_case(B, C, seed=11)
    one = SH.decode_masked_nki(q, comp, lbt, pos, gid)
    monkeypatch.setattr(SH, "SCORES_MAX_NLB", lbt.shape[1] // 2)
    calls = []
    real = SH._decode_kernel("scores")

    class Count:
        def __getitem__(self, grid):
            def call(*a):
                calls.append(a[2].shape[1])
                return real[grid](*a)
            return call

    monkeypatch.setitem(SH._DECODE_NKI, "scores", Count())
    two = SH.decode_masked_nki(q, comp, lbt, pos, gid)
    assert calls == [lbt.shape[1] // 2] * 2
    assert torch.equal(two.view(torch.int32), one.view(torch.int32))
    want = SH._mask4(Q.indexer_scores(q[:, None], Q.gather_context(comp, lbt)), pos.view(B, 1), gid)
    assert torch.equal(two == Q._NEG, want == Q._NEG)
    assert bool(((two - want).abs() <= SH.scores_tolerance(q, comp, lbt)).all())


@pytest.mark.parametrize("R,bits", [(16, 12), (32, 16), (16, 15)])
def test_count_kernel_rows(R, bits):
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_qsa_sharded import _cands

    cv, cg = _cands(R, bits, seed=R * bits, ties=True, sparse_rows=True)
    out = Sim(KC.KERNELS[bits])[2](cv.view(R, -1), cg.view(R, -1)).view(R, 1, 3)
    thr, on, gs = SH.count_threshold(cv, cg, bits)
    assert torch.equal(out[..., 0:1].view(torch.int32), thr.view(torch.int32))
    assert torch.equal(out[..., 1:2] > 0.5, on) and torch.equal(out[..., 2:3], gs)


def test_count_nki_64_rows(sim_kernels):
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_qsa_sharded import _cands

    cv, cg = _cands(64, 14, seed=5, ties=True, sparse_rows=True)
    got, want = SH.count_threshold_nki(cv, cg, 14), SH.count_threshold(cv, cg, 14)
    assert all(torch.equal(a, b) for a, b in zip(got, want))


@pytest.mark.parametrize("R, NG", [(13, 1024), (16, 8192)])
def test_topk512v_values(R, NG):
    """qsa_topk512v: the stable-sort top-512 set and x at its ids bit for bit (-0.0, denormals, -1e30, ties, huge
    values; a partial 8-row tile; bf16 and fp32 counting widths), the same ids as the engine's `qsa_topk512`."""
    g = torch.Generator().manual_seed(R)
    x = torch.randn(R, NG, generator=g) * 3
    x[0, ::3] = -0.0
    x[1, :NG // 2] = 1e-40                                             # denormal ties
    x[2] = torch.round(x[2] * 2) / 2                                   # few distinct values
    x[3, 600:] = Q._NEG                                                # fewer than 512 above the mask
    x[4, ::7] = 3e38
    x[5] = -(torch.arange(NG).float() * Q._TIE_EPS)                    # zero scores minus the tie term
    val, idx = _sim_radix_vi32(x, SH.K_SEL)                            # values checked bitwise inside
    ref = torch.sort(-x, dim=-1, stable=True).indices[:, :SH.K_SEL]
    old = Sim(qsa_topk512)[2](x, *select_consts())
    for r in range(R):
        assert sorted(idx[r].tolist()) == sorted(ref[r].tolist()) == sorted(old[r].tolist()), r


def test_radix_selection_forced_ties(sim_kernels):
    """select "radix" (radix select kernel + NKI counting, `select_masked4`) == the CPU stable-sort chain as selected
    sets on the forced-tie rows (C = 16,384: 1,024 local groups per shard), in decode batches of 16 rows."""
    glob, pos, _ = _tie_rows()
    R, NG = glob.shape
    gid = torch.arange(NG)
    shard_sc = [glob[:, ((gid // 8) % S) == s].contiguous() for s in range(S)]
    tabs = [SH.gid_table(NG // S, s) for s in range(S)]
    B = 16
    for r0 in range(0, R - B + 1, B):
        P = pos[r0:r0 + B].view(B, 1)

        def body(s, ag, rs):
            m = SH._mask4(shard_sc[s][r0:r0 + B, None], P, tabs[s])
            shv = torch.tensor([s])
            return (SH.select_masked4(m, P, shv, _sim_radix_vi32, ag, SH.count_threshold_nki),
                    SH.select_masked4(m, P, shv, SH._topk_stable_vi32, ag, SH.count_threshold))
        for s, (new, ref) in enumerate(run_shards(body)):
            assert SH._selected_sets(*new) == SH._selected_sets(*ref), (r0, s)


def test_kernel_rows():
    """Launch rows: even, per program <= 4 or a multiple of the attention kernel's softmax group."""
    assert SH.SGROUP_NKI == DK.SGROUP and SH.DECODE_PROGRAMS * 32 == SH.DECODE_KERNEL_ROWS
    assert [SH.decode_kernel_rows(n) for n in (1, 2, 3, 5, 8, 9, 10, 16, 17, 33, 64)] == \
        [2, 2, 4, 6, 8, 16, 16, 16, 24, 40, 64]
    assert SH._row_launches(70) == [(0, 64, 64), (64, 6, 6)]


def _partial64(q12, K, V, mask):
    """`qsa_sharded._partial` in float64 (fp32 results). The fp32 CPU matmul of the reference itself varied between
    processes on this host (one run in ~6 gave l off by 3e-5 relative, the kernel's l unchanged), so the kernel is
    checked against the exact values."""
    logits = torch.matmul(q12.double(), K.double().transpose(-1, -2)) / math.sqrt(q12.shape[-1])
    logits = logits.masked_fill(~mask[:, None, :], Q._NEG)
    m = logits.amax(dim=-1)
    p = torch.exp(logits - m[..., None]) * mask[:, None, :].double()
    o = torch.matmul(p.float().to(torch.bfloat16).double(), V.double())
    return m.float(), p.sum(dim=-1).float(), o.float()


@pytest.mark.parametrize("B", [2, 5, 10, 16, 64, 70])
def test_attention_kernel_partials(sim_kernels, B):
    cache, lbt, pos, groups, valid = _attn_case(B, 16384, seed=B, shard=2)
    q12 = torch.randn(B, 12, Q.HEAD_DIM, generator=torch.Generator().manual_seed(B)).to(torch.bfloat16)
    W = (SH.K_SEL + 1) * Q.RATIO
    Kg = Q.gather_selected(cache["k"], lbt, groups).reshape(B, W, Q.HEAD_DIM)
    Vg = Q.gather_selected(cache["v"], lbt, groups).reshape(B, W, Q.HEAD_DIM)
    m, l, o = _partial64(q12, Kg, Vg, valid.reshape(B, W))
    km, kl, ko = SH.decode_partials_nki(q12, cache, lbt, groups, valid)
    ok = l > 0
    assert bool(ok.any()) and not bool(ok[1].any())
    assert float((km - m)[ok].abs().max()) <= 1e-5 and float(((kl - l) / l.clamp_min(1e-30))[ok].abs().max()) <= 1e-5
    on, kn = o / l.clamp_min(1e-30)[..., None], ko / kl.clamp_min(1e-30)[..., None]
    assert float((kn - on)[ok].norm() / on[ok].norm()) <= 2e-4
    assert bool((km[~ok] == -1e29).all()) and float(kl[~ok].abs().max()) == 0 and float(ko[~ok].abs().max()) == 0


def test_attention_kernel_ids(sim_kernels):
    """The kernel's in-SBUF group rows: a pool past 2^16 group rows (all three 8-bit digits of the transposed layout),
    block ids past the pool, group ids below 0 and past the block table (clamped as `group_slots` + clamp)."""
    B, nblk = 4, 8300
    cache, lbt, pos, groups, valid = _attn_case(B, 16384, seed=7, shard=1, nblk=nblk)
    lbt = (lbt + 8100).clamp_max(nblk - 1)
    lbt[:, 1::7] = nblk + 50                                           # past the pool: the last group row
    g = groups.clone()
    g[:, 0, 3:SH.K_SEL:5] = -7                                         # below 0: group 0
    g[:, 0, 4:SH.K_SEL:5] = lbt.shape[1] * SH.GPB + 13                 # past the table: the last block
    valid = valid.clone()                                              # a selected group: all 4 tokens visible
    more = torch.rand(B, SH.K_SEL, generator=torch.Generator().manual_seed(3)) < .3
    more[2] = True
    valid[:, 0, :SH.K_SEL * Q.RATIO] |= more.repeat_interleave(Q.RATIO, -1)
    q12 = torch.randn(B, 12, Q.HEAD_DIM, generator=torch.Generator().manual_seed(11)).to(torch.bfloat16)
    NR, W = nblk * SH.GPB, (SH.K_SEL + 1) * Q.RATIO
    rows = Q.group_slots(lbt, g[:, 0]).clamp(0, NR - 1).long()
    assert int(rows.max()) >= 1 << 16
    Kg = cache["k"].reshape(NR, Q.RATIO, Q.HEAD_DIM)[rows].reshape(B, W, Q.HEAD_DIM)
    Vg = cache["v"].reshape(NR, Q.RATIO, Q.HEAD_DIM)[rows].reshape(B, W, Q.HEAD_DIM)
    m, l, o = _partial64(q12, Kg, Vg, valid.reshape(B, W))
    km, kl, ko = SH.decode_partials_nki(q12, cache, lbt, g, valid)
    ok = l > 0
    assert bool(ok[2].all())
    assert float((km - m)[ok].abs().max()) <= 1e-5 and float(((kl - l) / l.clamp_min(1e-30))[ok].abs().max()) <= 1e-5
    on, kn = o / l.clamp_min(1e-30)[..., None], ko / kl.clamp_min(1e-30)[..., None]
    assert float((kn - on)[ok].norm() / on[ok].norm()) <= 2e-4


@pytest.mark.parametrize("lookup", DK.LOOKUPS)
def test_attention_lookups_on_failing_draws(lookup):
    """Plan 56: every block lookup of the attention kernel on the device-failing draws (the self-test's seed-4321
    inputs at (24,000 blocks, 24 rows) and (18,433, 30) at kv_shards 2, C 262k: NLB 4,096; the original "gather" read
    block 0 for some slots of one row of each on device, j236 / j239 / j242), their block ids folded into a 3,000-block
    pool (the same table columns and selection), and on seeded `attn_draw`s: the group rows the kernel builds (the
    debug dump, row-major and back from slot-major) equal the host's `group_slots` + clamp, the partials match the
    host's. The simulator cannot show the device fault: it runs every instruction to completion in program order,
    with no engine concurrency and no model of the GpSimd gather's implementation (j242: exact on the failing
    inputs); the start-up self-test's many draws are the device check."""
    SH.configure(2, sink=True)
    try:
        n_local, N = 262144 // (SH.KV_SHARDS * Q.RATIO), 3000
        pools = Q.new_cache(N, 1)
        SH._fill_pools(pools, names=("k", "v"))
        kern = Sim(DK.attn_variant(lookup, dump=True))
        W = (SH.K_SEL + 1) * Q.RATIO
        draws = [SH.regression_draw(nb, R, n_local, N) for nb, R in SH.ATTN_REGRESSION]
        draws += [SH.attn_draw(7 + i, R, N, 4096) for i, R in enumerate((6, 16))]
        for q12, lbt, gs, vs in draws:
            R = q12.shape[0]
            want = Q.group_slots(lbt, gs[:, 0]).clamp(0, N * SH.GPB - 1)
            gid = (gs[:, 0].clamp_min(0) >> 3).clamp_max(lbt.shape[1] - 1) * 8 + (gs[:, 0].clamp_min(0) & 7)
            (_, n, m), = SH._row_launches(R)
            a = SH.decode_attn_args(*(SH._rows(t, 0, n, m) for t in (q12,)), pools,
                                    *(SH._rows(t, 0, n, m) for t in (lbt, gs, vs)))
            ko, st, dbg = kern[SH.DECODE_PROGRAMS](*a)
            dbg = dbg[:R].long()
            assert torch.equal(dbg[:, 1], want.long()), int((dbg[:, 1] != want).sum())
            assert torch.equal(dbg[:, 0], (gid if lookup == "dma" else want).long())
            m_, l_, o_ = _partial64(q12, Q.gather_selected(pools["k"], lbt, gs).reshape(R, W, Q.HEAD_DIM),
                                    Q.gather_selected(pools["v"], lbt, gs).reshape(R, W, Q.HEAD_DIM), vs.reshape(R, W))
            km, kl, ko = st[0].view(m, 12)[:R], st[1].view(m, 12)[:R], ko[:R]
            ok = l_ > 0
            assert float((km - m_)[ok].abs().max()) <= 1e-5
            assert float(((kl - l_) / l_.clamp_min(1e-30))[ok].abs().max()) <= 1e-5
            on, kn = o_ / l_.clamp_min(1e-30)[..., None], ko / kl.clamp_min(1e-30)[..., None]
            assert float((kn - on)[ok].norm() / on[ok].norm()) <= 2e-4
    finally:
        SH.configure(4)


def test_attention_nki_merge(sim_kernels):
    """attention_nki == attention (4 shards in threads: q all-gather, partials, LSE merge) within BF16."""
    B, C = 16, 16384
    cases = [_attn_case(B, C, seed=40 + s, shard=s) for s in range(S)]
    for s in range(1, S):  # one request set: the same positions on every shard
        cases[s] = cases[s][:2] + (cases[0][2],) + cases[s][3:]
    q = [torch.randn(B, 1, 3, Q.HEAD_DIM, generator=torch.Generator().manual_seed(s)).to(torch.bfloat16)
         for s in range(S)]

    def body(s, ag, rs):
        cache, lbt, pos, groups, valid = cases[s]
        shv = torch.tensor([s])
        return (SH.attention_nki(q[s], cache, lbt, pos.view(B, 1), groups, valid, shv, ag, rs),
                SH.attention(q[s], cache, lbt, pos.view(B, 1), groups, valid, shv, ag, rs))
    for s, (got, want) in enumerate(run_shards(body)):
        assert got.shape == want.shape == (B, 1, 3, Q.HEAD_DIM) and got.dtype == torch.bfloat16
        d = (got.float() - want.float()).norm() / want.float().norm()
        assert float(d) <= 1e-2, (s, float(d))


@pytest.mark.parametrize("ctx", [[9003], [9003, 16000, 2047, 12345, 40, 5000, 16383, 8191, 777, 14000, 3000, 10001,
                                          6543, 15999, 2500, 11111]])
def test_decode_front_back_engine_knobs(sim_kernels, monkeypatch, W, ctx):
    """decode_front(select "radix", scores "nki") + decode_back(attn "nki"), the simulated kernels, == the ported
    decode_front / decode_back (torch select, scores and attention) on the same caches, 4 shards in threads: the same
    global token sets and per-rank y within BF16. B = 1: count_threshold_r16 and 2-row kernel launches."""
    monkeypatch.setitem(SH._DECODE_NKI, "topkv", _TOPKV_SIM)
    monkeypatch.setattr(Q, "_RADIX", Q._RADIX or object())  # the radix envelope's "kernel importable" (CPU host)
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import AGENTX_2CHIP_IMPLS

    knobs = tuple(AGENTX_2CHIP_IMPLS[k] for k in ("qsa_decode_select", "qsa_decode_scores", "qsa_decode_attn"))
    C = 16384
    st = Setup(W, C, ctx, seed=11 + len(ctx))
    pos, x = torch.tensor(ctx), H.make_x(len(ctx), seed=5 + len(ctx))

    def run(sel, sc, at):
        def body(s, ag, rs):
            shv, cache = torch.tensor([s]), {k: v.clone() for k, v in st.lcache[s].items()}
            q, gate, groups, valid = SH.decode_front(x, W["ranks"][s], cache, st.tab, pos, st.lbt[s], shv, ag=ag,
                                                     gid_tab=SH.gid_table(GID_N, s), select_impl=sel, scores_impl=sc)
            y = SH.decode_back(q, gate, groups, valid, cache, pos, st.lbt[s], shv, W["ranks"][s]["o_proj"], ag=ag,
                               rs=rs, attn_impl=at)
            return y, groups, valid
        return run_shards(body)

    new, old = run(*knobs), run("torch", "torch", "torch")
    assert _decode_sets([r[1] for r in new], [r[2] for r in new]) == _decode_sets([r[1] for r in old],
                                                                                    [r[2] for r in old])
    for s in range(S):
        assert new[s][0].shape == old[s][0].shape and new[s][0].dtype == old[s][0].dtype
        d = (new[s][0].float() - old[s][0].float()).norm() / old[s][0].float().norm()
        assert float(d) <= 1e-2, (s, float(d))


def test_fill_pools():
    c = Q.new_cache(300, 1)
    SH._fill_pools(c)
    assert not c["comp"][5].any() and bool(c["comp"][4].any()) and bool(c["k"][5].any())
    assert not torch.equal(c["k"], c["v"]) and not c["raw"].any()
    for t in (c["k"], c["v"], torch.cat([c["comp"][:5], c["comp"][6:]])):
        rows = t.reshape(-1, t.shape[-1])
        assert torch.unique(rows, dim=0).shape[0] == rows.shape[0]
        assert float(rows.float().abs().max()) <= 0.75
    SH._fill_pools(c, zero=True)
    assert not any(bool(t.any()) for t in c.values())


def test_self_test_on_engine_pools(sim_kernels, monkeypatch):
    """The engine's call: `decode_self_test` on one layer's empty pools (here 300 blocks, C = 16,384, 16 rows) passes
    on the simulated kernels, reports the pool size and leaves the pools all zero."""
    monkeypatch.setitem(SH._DECODE_NKI, "topkv", _TOPKV_SIM)
    monkeypatch.setattr(Q, "_RADIX", Q._RADIX or object())  # the radix envelope's "kernel importable" (CPU host)
    pools = Q.new_cache(300, 1)
    stats = SH.decode_self_test("cpu", 1024, rows=16, log=lambda *a: None, cache=pools, draws=3)
    assert stats["pool_blocks"] == 300 and stats["topk_values_mismatch"] == 0 and stats["attn_rel_l2"] <= 2e-3
    assert stats["attn_draws"] == 3 and stats["attn_draws_rel"] <= 2e-3
    assert not any(bool(t.any()) for t in pools.values())


def test_sim_selftest_served_shape():
    """service/sim_selftest (pd16_job's pre-launch check) at AGENTX_PD16's decode shape, in its own process (it swaps
    the module-global kernels for simulated ones): decode_self_test passes at the profile's rows / C / pool."""
    import json
    import subprocess
    import sys

    from merlin.serving.qwen3_8_flash_next.service.decode_shapes import shape_key
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    p = subprocess.run([sys.executable, "-m", "merlin.serving.qwen3_8_flash_next.service.sim_selftest", "--profile",
                        "AGENTX_PD16"], capture_output=True, text=True, timeout=1200)
    res = json.loads([ln for ln in p.stdout.splitlines() if ln.startswith("{")][-1])
    assert p.returncode == 0 and res["status"] == "pass", (res, p.stderr[-2000:])
    assert res["key"] == list(shape_key(PROFILES["AGENTX_PD16"])) and res["stats"]["attn_rel_l2"] <= 2e-3


def test_self_test_draws_catch_a_pattern_fault(sim_kernels, monkeypatch):
    """Plan 56: a lookup fault that the self-test's fixed draw does not hit (here: the 5th attention launch, the
    second seeded draw, reads the NULL block for two rows' first table columns) fails the start-up self-test,
    naming the draw; at kv_shards 2 the known failing draws run too (ids folded into the 300-block pool)."""
    monkeypatch.setitem(SH._DECODE_NKI, "topkv", _TOPKV_SIM)
    monkeypatch.setattr(Q, "_RADIX", Q._RADIX or object())
    real, calls = SH._DECODE_NKI["attn"], []

    class Faulty:
        def __getitem__(self, grid):
            def call(q, k, v, lbt, groups, vmask):
                calls.append(lbt.shape[0])
                if len(calls) == 5:
                    lbt = lbt.clone()
                    lbt[:2, :8] = 0
                return real[grid](q, k, v, lbt, groups, vmask)
            return call
    monkeypatch.setitem(SH._DECODE_NKI, "attn", Faulty())
    with pytest.raises(RuntimeError, match="attention partials, draw 1"):
        SH.decode_self_test("cpu", 1024, rows=16, log=lambda *a: None, cache=Q.new_cache(300, 1), draws=3)
    assert len(calls) == 5
    monkeypatch.setitem(SH._DECODE_NKI, "attn", real)
    SH.configure(2, sink=True)
    try:
        monkeypatch.setattr(SH._FPD, "front_pd_self_test", lambda *a, **k: {})
        stats = SH.decode_self_test("cpu", 2048, rows=24, log=lambda *a: None, cache=Q.new_cache(300, 1), draws=1)
        assert stats["attn_draws"] == 1 + len(SH.ATTN_REGRESSION) and stats["attn_draws_rel"] <= 2e-3
    finally:
        SH.configure(4)
