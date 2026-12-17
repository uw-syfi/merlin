"""The fused sharded QSA prefill front (`ops/qsa_sharded_front_nki.py`, `qsa_sharded.select_fused`; qsa.md "Fused
prefill front selection") in the NKI CPU simulator:

- K_A `qsa_front_local512`: the stable local top-512 SET of the masked rows R_h (both heads: the runtime row offset)
  and its values bit for bit, at T 64 / 512 / 1024 and NL 1,024 / 4,096 (two 2,048-column chunks: the tie count
  carried) / 16,384, on rows with exact ties straddling the 512th value and the chunk boundary, rows with fewer than
  512 visible groups and position 0;
- K_B `qsa_front_count`: `count_threshold` (thr bits, on, G* where on) and every shard's quota bit for bit on
  crafted candidates (ties over the shards, one shard holding all 512, +-0.0 at the threshold, fewer than 512
  finite candidates), each quarter (the runtime row offset);
- K_C `qsa_front_bias`: `group_bias(_mask_from(...))` bit for bit from the scores (quota 0 / partial / above the
  tie size, on = False, the open group on and off the owner, ties spread over chunks);
- `select_fused` on the 8 ranks of a TP group (threads: the "kv" and TP all-gathers) equals `select_split` with the
  stable local top-k + the served group bias, on every rank, on the forced-tie rows of test_qsa_sharded (exact ties
  at the 512th value, a shard's local boundary inside the tie, all-zero and all-equal rows, +-0, 150 / 511 / 512 /
  513 visible, open-group tails) in both row orders, and on wider random rows with ties (two chunks); and equals the
  unsharded reference (stable sort over all groups) on every row, the tie-cut rows included;
- `prefill_front` with select "nki" and PREFILL_SELECT "fused" (8 ranks, real projections and indexer) returns the
  served bias of its select "torch" mask; "rotational" keeps the control path (select_split);
- `front_self_test` passes on the simulated kernels (CPU device, both row counts).

    python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_front.py -q

At kv_shards 2 (run the file in a process that called `qsa_sharded.configure(2)` first) the kernel-level checks use
the glue's conventions: K_A's gids through `_gid4_to_true`, its and K_C's tie tags `_masked_values(kernel_tags=True)`,
K_B on `ks2_pad_candidates`' 4 slots (2 real, 2 padded: quota columns 2, 3 zero); the selection-level checks
(fused vs split, the unsharded reference) are unchanged:

    python -c "import sys, pytest; from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH; \
SH.configure(2); sys.exit(pytest.main(['-q', 'merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_front.py']))"
"""
from __future__ import annotations

import os
import threading

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_front_nki as FK  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.tests import qsa_harness as H  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_qsa_sharded import (  # noqa: E402, F401 (W: fixture)
    W, Setup, _gid_masks, _reference_masks, _shard_scores, _tie_rows, run_tp8)

S = SH.KV_SHARDS
_SIM_LOCK = threading.Lock()  # the simulator's backend is process-global: one simulated launch at a time


def _np(t):
    import ml_dtypes

    if t.dtype == torch.bfloat16:
        return t.float().numpy().astype(ml_dtypes.bfloat16)
    return t.contiguous().numpy()


class Sim:
    """`wrap_nki(nki.jit(kernel))[grid](*torch tensors)` in the NKI CPU simulator (torch tensors out, bf16 kept)."""

    def __init__(self, kernel):
        self.k = nki.simulate(nki.jit(kernel))

    def __getitem__(self, grid):
        def call(*args):
            with _SIM_LOCK:
                out = np.asarray(self.k[grid](*[_np(a) for a in args]))
            if out.dtype.name == "bfloat16":
                return torch.from_numpy(out.astype(np.float32)).to(torch.bfloat16)
            return torch.from_numpy(np.ascontiguousarray(out))
        return call


KA, KB, KCB = Sim(FK.qsa_front_local512), Sim(FK.qsa_front_count), Sim(FK.qsa_front_bias)
KS = Sim(FK.qsa_front_scores)


@pytest.fixture
def sim_front(monkeypatch):
    monkeypatch.setattr(SH, "_JIT_FRONT", {"local": KA, "count": KB, "bias": KCB, "scores": KS})


@pytest.mark.parametrize("T,NL", [(64, 1024), (512, 1024), (256, 4096)])
def test_scores(sim_front, T, NL):
    """K_S = indexer_scores with fp32 dots: within fp32 accumulation error of the fp64 value on Gaussian inputs (bf16
    dots are ~100x off), and bit for bit on front_test_qk's exact-dot inputs."""
    g = torch.Generator().manual_seed(T + NL)
    q = torch.randn(T, 4, 128, generator=g).to(torch.bfloat16)
    k = torch.randn(1, NL, 128, generator=g).to(torch.bfloat16)
    ks = SH.front_scores_nki(q, k)
    d64 = torch.matmul(q.double().reshape(1, T * 4, 128), k.double().transpose(1, 2))
    ref = d64.view(1, T, 4, NL).clamp_min(0).sum(dim=2) / 128 ** 0.5  # fp64 (indexer_scores casts to fp32)
    scale = ref.abs().amax(-1, keepdim=True)
    err = float(((ks.double() - ref).abs() / scale).max())
    err16 = float(((Q.indexer_scores_bf16(q[None], k).double() - ref).abs() / scale).max())
    assert ks.dtype == torch.float32 and tuple(ks.shape) == (1, T, NL)
    assert err < 1e-5 < 1e-3 < err16, (err, err16)
    q2, k2 = SH.front_test_qk(T, NL, torch.tensor([3.0]))
    assert torch.equal(SH.front_scores_nki(q2, k2).view(torch.int32), Q.indexer_scores(q2[None], k2).view(torch.int32))
    assert not torch.equal(Q.indexer_scores_bf16(q2[None], k2), Q.indexer_scores(q2[None], k2))


def _rand_rows(T, NL, seed, pos=None):
    """[1, T, NL] scores with exact ties (a block at the top of the visible range, a 0.5 tie straddling the
    2,048-column chunk boundary, repeated values), positions with < / = / > 512 visible groups globally."""
    g = torch.Generator().manual_seed(seed)
    sc = torch.randn(T, NL, generator=g)
    for r in range(T):
        k = r % 5
        if k == 1:
            sc[r, torch.randperm(NL, generator=g)[: NL // 8]] = 2.5        # many ties at the top
        elif k == 2:
            lo = min(2048, NL // 2) - 40
            sc[r, lo:lo + 80] = 1.9                                       # ties over the chunk boundary
        elif k == 3:
            sc[r] = sc[r].round()                                         # repeated integer values
        elif k == 4:
            sc[r, : NL // 2] = 0.0                                        # zeros: the tie-eps order
    C = NL * Q.RATIO * S
    if pos is None:
        pos = torch.randint(C // 2, C, (T,), generator=g)
        pos[:6] = torch.tensor([0, 4 * 511 + 3, 4 * 512, 4 * 513 + 2, 4 * 200, 4 * (NL + 3)])
    return sc[None], pos


def _ka_reference(sc, pos, s, h):
    T = sc.shape[1]
    shard = torch.tensor([s])
    masked = SH._masked_values(sc, pos.view(1, T), shard, kernel_tags=True)  # the kernel's tie tags (ks2: gid4)
    return SH._local_candidates(masked[:, h * T // 2:(h + 1) * T // 2], shard, SH._topk_stable_vi32)


def _check_cand(cand, lv, lgid):
    gk, ok = torch.sort(cand[1] if S == 4 else SH._gid4_to_true(cand[1]), -1)
    gw, ow = torch.sort(lgid[0], -1)
    assert torch.equal(gk, gw), int((gk != gw).any(-1).sum())
    vk, vw = torch.gather(cand[0], -1, ok), torch.gather(lv[0], -1, ow)
    assert torch.equal(vk.view(torch.int32), vw.view(torch.int32))


@pytest.mark.parametrize("T,NL", [(64, 1024), (512, 4096), (1024, 1024), (128, 16384)])
def test_local512(T, NL):
    sc, pos = _rand_rows(T, NL, seed=T + NL)
    s = S - 1
    nvl, s8 = SH.front_aux(pos.view(1, T), torch.tensor([s]), NL)
    for h in (0, 1):
        aux = torch.cat([nvl, s8, torch.zeros_like(nvl), torch.zeros_like(nvl)], -1)
        cand = KA[2](sc[0].contiguous(), aux, torch.tensor([[h * T // 2]], dtype=torch.int32))
        _check_cand(cand, *_ka_reference(sc, pos, s, h))


def test_front_aux_matches_masked_values():
    for NL in (1024, 4096):
        C = NL * Q.RATIO * S
        pos = torch.cat([torch.arange(0, 300), torch.randint(0, C, (500,))])
        for s in range(S):
            nvl, s8 = SH.front_aux(pos.view(1, -1), torch.tensor([s]), NL)
            vis = SH._masked_values(torch.zeros(1, pos.numel(), NL), pos.view(1, -1), torch.tensor([s])) > -1e29
            assert torch.equal(vis[0].sum(-1, keepdim=True).float(), nvl)
            assert torch.equal(vis[0], torch.arange(NL)[None] < nvl)    # a prefix in local order
            assert float(s8[0]) == 8.0 * s


def _cands(T, seed):
    """cand_all [4 T, 512] (shard s' values at rows [s' T, s' T + T/2), gids after) with crafted rows, and the
    candidates in count_threshold's form (cv, cg [1, T/2, 2048], lv / lgid per shard)."""
    g = torch.Generator().manual_seed(seed)
    Th = T // 2
    lv = [torch.randn(Th, 512, generator=g) for _ in range(S)]
    lg = [torch.stack([SH.local_group_ids(4096, torch.tensor([s]), "cpu")[torch.randperm(4096, generator=g)[:512]]
                       for _ in range(Th)]).float() for s in range(S)]
    for r in range(Th):
        k = r % 7
        if k == 1:      # ties at the threshold over every shard
            for s in range(S):
                lv[s][r, :40] = 1.25
                lv[s][r, 40:120] = 3.0 + torch.rand(80, generator=g)
        elif k == 2:    # one shard holds all 512 (others far below)
            lv[0][r] = 5.0 + torch.rand(512, generator=g)
            lv[0][r, 300:] = 5.0
            for s in range(1, S):
                lv[s][r] = -3.0
        elif k == 3:    # +-0.0 at the threshold
            for s in range(S):
                lv[s][r] = torch.where(torch.rand(512, generator=g) < 0.5, -0.0, 0.0)
                lv[s][r, :30] = 2.0
        elif k == 4:    # fewer than 512 finite candidates (on = False)
            for s in range(S):
                lv[s][r, 100:] = Q._NEG
        elif k == 5:    # exactly 512 finite
            for s in range(S):
                lv[s][r, 128:] = Q._NEG
        elif k == 6:    # every candidate equal
            for s in range(S):
                lv[s][r] = 0.5
    ca = torch.cat([torch.cat([lv[s], lg[s]], 0) for s in range(S)], 0)
    cv = torch.cat(lv, -1)[None]
    cg = torch.cat(lg, -1)[None]
    return ca, cv, cg, lv, lg


def _kb_input(ca, T):
    """K_B's [4 T, 512] input: ca itself at 4 shards; at 2, `ks2_pad_candidates` of the K_A form (gids as K_A emits
    them: the 4-shard formula, from the true gids g as (g // 16) * 32 + g % 16)."""
    if S == 4:
        return ca
    c = ca.view(2, 2, T // 2, 512).clone()
    c[:, 1] = torch.div(c[:, 1], 16, rounding_mode="floor") * 32 + torch.remainder(c[:, 1], 16)
    return SH.ks2_pad_candidates(c.reshape(2 * T, 512))


@pytest.mark.parametrize("T", [64, 512, 1024])
def test_count(T):
    ca, cv, cg, lv, lg = _cands(T, seed=T)
    thr, on, gs = SH.count_threshold(cv, cg, SH._gid_bits(4096))
    quota = torch.cat([Q._count((lv[s][None] == thr) & on & (lg[s][None] <= gs)) for s in range(S)]
                      + [torch.zeros_like(thr)] * (4 - S), -1)
    RQ = T // 8
    ca = _kb_input(ca, T)
    for q_ in range(4):                                                  # K_B's quarters (4 slots at ks2 too)
        got = KB[2](ca, torch.tensor([[q_ * RQ]], dtype=torch.int32))
        r = slice(q_ * RQ, (q_ + 1) * RQ)
        assert torch.equal(got[:, 0].view(torch.int32), thr[0, r, 0].view(torch.int32))
        assert torch.equal(got[:, 1], on[0, r, 0].float())
        o = on[0, r, 0]
        assert torch.equal(got[o, 2], gs[0, r, 0][o])
        assert torch.equal(got[:, 3:7], quota[0, r])
        assert not bool(got[~o, 3:7].any())
    assert bool((quota > 1).any()) and bool((~on).any())


@pytest.mark.parametrize("T,NL", [(256, 2048), (128, 8192)])
def test_bias_from_scores(T, NL):
    sc, pos = _rand_rows(T, NL, seed=7 * T + NL)
    s = min(2, S - 1)
    shard = torch.tensor([s])
    masked = SH._masked_values(sc, pos.view(1, T), shard, kernel_tags=True)  # K_C's tie tags (ks2: gid4)
    lv, _ = SH._topk_stable_vi32(masked, 512)
    thr = lv[..., 383:384].clone()                                       # a value inside the visible range
    on = thr > Q._NEG
    n = ((masked == thr) & on).sum(-1, keepdim=True).float()
    quota = torch.stack([n[0, r] * [0.0, 0.5, 1.0, 3.0][r % 4] for r in range(T)])[None].floor()
    on[0, ::9] = False
    thr[0, ::9] = Q._NEG
    og = SH.open_group_local(pos.view(1, T), shard)
    want = SH.group_bias(SH._mask_from(masked, thr, on, quota), og)
    nvl, s8 = SH.front_aux(pos.view(1, T), shard, NL)
    st = torch.cat([thr[0], on[0].float(), quota[0], og[0], nvl, s8, torch.zeros_like(nvl), torch.zeros_like(nvl)],
                   -1)
    got = KCB[2](sc[0].contiguous(), st)
    assert torch.equal(got, want[0])
    assert bool((og >= 0).any()) and bool((og < 0).any())


def _served_split_bias(sc, P, s, h, ag, ag_tp):
    shv = torch.tensor([s])
    og = SH.open_group_local(P, shv)
    return SH.select_split(sc, P, shv, torch.tensor([S * h + s]), SH._topk_stable_vi32, ag, ag_tp,
                           lambda m, thr, on, quota: SH.group_bias(SH._mask_from(m, thr, on, quota), og))


def _fused_vs_split(glob, pos):
    R, NG = glob.shape
    sc, P = [x[None] for x in _shard_scores(glob)], pos.view(1, -1)

    def body(h, s, ag, ag_tp):
        shv = torch.tensor([s])
        return (SH.select_fused(sc[s], P, shv, torch.tensor([S * h + s]), ag, ag_tp),
                _served_split_bias(sc[s], P, s, h, ag, ag_tp))

    res = run_tp8(body)
    for s in range(S):
        for h in range(2):
            assert torch.equal(res[(h, s)][0], res[(0, s)][1]), (h, s)
            assert torch.equal(res[(h, s)][1], res[(0, s)][1]), (h, s)
    return res


def test_fused_vs_split_forced_ties(sim_front):
    glob, pos, conc = _tie_rows()
    R, NG = glob.shape
    g = torch.Generator().manual_seed(5)
    pad = 64 - R
    glob = torch.cat([glob, torch.randn(pad, NG, generator=g)])
    pos = torch.cat([pos, torch.randint(2000, 4 * NG, (pad,), generator=g)])
    ref, _ = _reference_masks(glob, pos)
    for order in (torch.arange(64), torch.roll(torch.arange(64), 32)):
        res = _fused_vs_split(glob[order], pos[order])
        NL = NG // S
        sel = []
        for s in range(S):
            og = SH.open_group_local(pos[order].view(1, -1), torch.tensor([s]))
            m = res[(0, s)][0][0] == 0
            ogl = og[0, :, 0].long()
            own = ((ogl >= 0) & (ogl < NL)).nonzero().flatten()
            m[own, ogl[own]] = False                                     # the open group (never a selected group)
            sel.append(m)
        assert torch.equal(_gid_masks(NG, sel), ref[order])              # the unsharded stable reference, every row


def test_fused_vs_split_wide(sim_front):
    NG = 4 * 4096                                                        # NL 4,096: two chunks per row
    T = 32
    g = torch.Generator().manual_seed(9)
    glob = torch.rand(T, NG, generator=g) * 3
    for r in range(T):
        if r % 3 == 0:
            glob[r, torch.randperm(NG, generator=g)[:900]] = 2.999       # a tie over the shards at the top
        if r % 3 == 1:
            glob[r, 4000:4400] = 2.9999                                  # a tie on two chunks
    pos = torch.randint(4 * NG // 2, 4 * NG, (T,), generator=g)
    pos[:3] = torch.tensor([0, 4 * 512, 4 * 513 + 1])
    _fused_vs_split(glob, pos)


def _cpu_control(monkeypatch):
    """The control front's device pieces as their torch forms (barrier: a copy; NKI top-k: the stable sort;
    group_bias_nki: group_bias of the bool mask)."""
    monkeypatch.setattr(SH.G, "fusion_barrier", lambda t: t)
    monkeypatch.setattr(Q, "_topk_nki_vi", SH._topk_stable_vi32)
    monkeypatch.setattr(SH, "group_bias_nki", lambda m, thr, on, quota, og: SH.group_bias(SH._mask_from(
        m, thr, on, quota), og))


def test_front_self_test_sim(sim_front, monkeypatch):
    _cpu_control(monkeypatch)
    st = SH.front_self_test("cpu", 1024, rows=(512, 1024), log=lambda *a: None)
    assert st["T1024"]["on_rows"] > 0 and st["T1024"]["tied_quota_rows"] > 0
    assert st["whole512"]["sel_max"] > 0


def test_front_self_test_draws_name_a_faulty_pattern(sim_front, monkeypatch):
    """Plan 56: `draws` score patterns per row count; a K_A whose gathered values go wrong on one pattern only (here:
    its 2nd launch, draw 1) fails the self-test naming the draw; without the fault the draws pass."""
    _cpu_control(monkeypatch)
    st = SH.front_self_test("cpu", 1024, rows=(512,), log=lambda *a: None, draws=3)
    assert st["T512"]["draws"] == 3
    real, calls = SH._JIT_FRONT["local"], []

    class Faulty:
        def __getitem__(self, grid):
            def call(*a):
                out = real[grid](*a)
                calls.append(1)
                if len(calls) == 2:  # the candidates [rows, 2, 512] (values, gids): five values read as 0
                    out = out.clone()
                    out.view(-1)[:5] = 0.0
                return out
            return call
    monkeypatch.setitem(SH._JIT_FRONT, "local", Faulty())
    with pytest.raises(RuntimeError, match=r"K_A candidates.*draw 1, kernel local"):
        SH.front_self_test("cpu", 1024, rows=(512,), log=lambda *a: None, draws=3)


def test_front_whole_check_catches_bf16_dots(sim_front, monkeypatch):
    """The whole-front check fails when the fused front's dots are rounded like bf16 (the j127 symptom)."""
    _cpu_control(monkeypatch)
    monkeypatch.setattr(SH, "front_scores_nki", lambda q, k: Q.indexer_scores_bf16(q[None], k))
    with pytest.raises(RuntimeError, match="K_S scores"):
        SH._front_whole_check("cpu", 1024, 512, 1, S + 1, lambda f: f)


def test_fused_ok():
    for T in (128, 512, 1024, 2048):
        for NL in (1024, 4096, 8192, 16384):
            assert SH.fused_ok(T, NL)
    assert not SH.fused_ok(4096, 1024) and not SH.fused_ok(48, 1024) and not SH.fused_ok(512, 3072)


def test_prefill_front_dispatch(sim_front, W, monkeypatch):
    """prefill_front, select "nki": the fused path by default, the bias of the select "torch" mask on every rank."""
    monkeypatch.setattr(SH.G, "fusion_barrier", lambda t: t)            # an NKI HBM copy on the device
    called = []
    fused = SH.select_fused
    monkeypatch.setattr(SH, "select_fused", lambda *a: called.append(1) or fused(*a))
    C, start, T = 16384, 8192, 512
    st = Setup(W, C, [start], seed=3)
    pos, seq_end, x = torch.arange(start, start + T), torch.tensor([start + T]), H.make_x(T, seed=4)

    def body(h, s, ag, ag_tp):
        shv, tp = torch.tensor([s]), torch.tensor([S * h + s])
        out = {}
        for sel in ("torch", "nki"):
            cache = {k: v.clone() for k, v in st.lcache[s].items()}
            out[sel] = SH.prefill_front(x, W["ranks"][s], cache, st.tab, pos, seq_end, st.lbt[s][0], shv, ag=ag,
                                        select_impl=sel, tp_rank=tp, ag_tp=ag_tp)[2]
        return out

    res = run_tp8(body)
    assert len(called) == 2 * S
    for (h, s), out in res.items():
        og = SH.open_group_local(pos.view(1, T), torch.tensor([s]))
        assert out["nki"].dtype == torch.bfloat16
        assert torch.equal(out["nki"], SH.group_bias(out["torch"], og)), (h, s)
    monkeypatch.setattr(SH, "PREFILL_SELECT", "rotational")                 # the control: select_split
    called.clear()
    split = []
    monkeypatch.setattr(SH, "select_split", lambda *a: split.append(a[4]) or torch.zeros(1))
    run_tp8(body)
    assert not called and sum(f is Q._topk_nki_vi for f in split) == 2 * S and len(split) == 4 * S


def test_prefill_front_pieces_sim(sim_front, W, monkeypatch):
    """Plan 48's front stages (`prefill_front_proj` -> `_scores` -> `_select`, the engine's "op" granularity
    attribution) against `prefill_front` (fused path), with the front kernels simulated: the same q / gate / group
    bias / valid and the same cache writes on every rank."""
    monkeypatch.setattr(SH.G, "fusion_barrier", lambda t: t)
    C, start, T = 16384, 8192, 512
    st = Setup(W, C, [start], seed=5)
    pos, seq_end, x = torch.arange(start, start + T), torch.tensor([start + T - 37]), H.make_x(T, seed=6)
    assert SH.front_split_ok("nki", "torch")

    def body(h, s, ag, ag_tp):
        shv, tp = torch.tensor([s]), torch.tensor([S * h + s])
        lbt = st.lbt[s][0]
        c1 = {k: v.clone() for k, v in st.lcache[s].items()}
        want = SH.prefill_front(x, W["ranks"][s], c1, st.tab, pos, seq_end, lbt, shv, ag=ag, select_impl="nki",
                                tp_rank=tp, ag_tp=ag_tp)
        c2 = {k: v.clone() for k, v in st.lcache[s].items()}
        q, gate, q_idx = SH.prefill_front_proj(x, W["ranks"][s], c2, st.tab, pos, seq_end, lbt, shv)
        sc = SH.prefill_front_scores(q_idx, c2, lbt)
        groups, valid = SH.prefill_front_select(sc, pos, lbt, shv, tp, ag=ag, ag_tp=ag_tp)
        return want, (q, gate, groups, valid), c1, c2

    for (h, s), (want, got, c1, c2) in run_tp8(body).items():
        for a, b in zip(want, got):
            assert a.dtype == b.dtype and torch.equal(a, b), (h, s)
        for k in c1:  # bitwise past the NULL block 0 (non-owned rows all land there: last writer wins, any order)
            a, b = c1[k][1:], c2[k][1:]
            assert torch.equal(a.view(torch.int16 if a.element_size() == 2 else torch.int32),
                               b.view(torch.int16 if b.element_size() == 2 else torch.int32)), (h, s, k)
