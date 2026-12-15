"""Plan 70's chunk back (S1): the window-aware union prep / plan (`ops/qsa_union_pd_nki.py`, module docstring
"Windows") and the chunk glue (`ops/qsa_chunk_pd.py`, "chunk back") in the NKI CPU simulator, at the P/D prefill
engine's layout (kv_shards 2, 12 Q heads per KV head):

- the prep over W windows (lbt [W, NL / 8]): every window's tiles hold the one-window prep's records and union sizes
  for that window's rows and table, bit for bit (W 2 / 4, an odd tile count per window, the engine's 512-row windows
  with a short last group, every block lookup, an empty window and the largest union);
- the plan over W windows (pbase [1, W]): equal bases give the one-window plan's outputs bit for bit; distinct bases
  (one negative: half 1 of a chunk below C / 2) keep its streams and give each tile's V tiles at its window's base;
- the chunk's prep + plan + attention vs each window's one-window kernels: o / m / l bitwise on every real row (both
  shards, windows at distinct depths, a shallow one, an odd tile count per window);
- the chunk back (`prefill_back_chunk`: one q gather, one kernel set, one merge, one o_proj) vs the window backs
  (`qsa_sharded.prefill_back`'s union path per window), and the split bucket's `prefill_back_chunk_h0` / `_h1` vs
  `prefill_back_h0` / `_h1` per window (a window straddling C / 2, one deep): the attention bitwise, the output
  bitwise;
- the startup self-test (`chunk_back_self_test`) passes on the simulated kernels, catches a planted base error and a
  planted run-to-run difference, and leaves its pools zero;
- the window prep / plan lower with every DMA at oob_mode error, pass the BIR checks and compile with neuronx-cc
  (trn2, LNC2) at the engine's shapes with equal per-program instruction counts.

    python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_chunk_back.py -q -n 2
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_chunk_pd as CK  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd_nki as UK  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_qsa_union_pd as TU  # noqa: E402

SIM = TU.SIM
BUILD = dict(kt=1024, variant="pe", oob="syncpk")  # the engine's (qsa_sharded.UNION_PD_KT / _VARIANT / _OOB)


@pytest.fixture
def ks2():
    """qsa_sharded at kv_shards 2 (the q gather and the cross-shard merge are its); restored after."""
    prev = SH.KV_SHARDS
    SH.configure(2)
    yield
    SH.configure(prev)


def _bias(sel):
    return torch.from_numpy(np.where(sel, 0.0, 2.0 ** 22).astype(np.float32)).to(torch.bfloat16)


# ----------------------------------------------------------------------------- prep
@pytest.mark.parametrize("W,Tw,NL,lookup", [(4, 40, 1024, "chunk"), (2, 45, 2048, "chunk"), (4, 45, 1024, "sep"),
                                            (2, 512, 1024, "chunk"), (4, 25, 256, "gather")])
def test_window_prep_equals_the_window_preps(W, Tw, NL, lookup):
    """Window v's tiles [v NTw, (v + 1) NTw) of the W-window prep = the one-window prep of window v's rows and table
    (its first NTw tiles: the one-window prep pads an odd count with an empty tile), records and union sizes."""
    rng = np.random.default_rng(W * 1000 + Tw + NL)
    sels, lbts = [], []
    for v in range(W):
        sel = rng.random((Tw, NL)) < (0.02, 0.05, 0.0, 0.01)[v % 4]      # window 2: nothing selected
        if v == 1 and Tw >= 40:
            sel[10:20] = False
            sel[10:20, rng.integers(0, NL, 3)] = True                      # three groups
            for r in range(30, 40):                                        # the largest union: disjoint 513-sets
                sel[r] = False
                sel[r, (np.arange(513) * 10 + r - 30) % NL] = True
        sels.append(sel)
        lbts.append(rng.integers(1, 9000, NL // 8).astype(np.int32))
    gb = torch.cat([_bias(s) for s in sels], 0)
    lbt = torch.from_numpy(np.stack(lbts))
    prep = TU.Sim(UK.prep_variant(lookup))[2]
    rec, ucnt = prep(gb, lbt)
    NTw = -(-Tw // UK.TR)
    _, _, _, RT = UK.prep_geometry(Tw, NL)
    assert tuple(rec.shape) == (W * NTw * RT, 256) and tuple(ucnt.shape) == (W * NTw, 1)
    for v in range(W):
        rw, uw = prep(gb[v * Tw:(v + 1) * Tw], lbt[v:v + 1])
        TU._check_prep(sels[v], lbts[v][None], rw.numpy(), uw.numpy())
        assert torch.equal(rec[v * NTw * RT:(v + 1) * NTw * RT], rw[:NTw * RT]), v
        assert torch.equal(ucnt[v * NTw:(v + 1) * NTw], uw[:NTw]), v
    if W > 2:
        assert int(ucnt[2 * NTw:3 * NTw].sum()) == 0                    # the empty window


def test_window_prep_barrier_and_delay_variants():
    """The W-window prep's core barrier (served) / no barrier / program-1 delay forms write the same records."""
    rng = np.random.default_rng(5)
    W, Tw, NL = 4, 40, 1024
    gb = _bias(rng.random((W * Tw, NL)) < 0.03)
    lbt = torch.from_numpy(rng.integers(1, 9000, (W, NL // 8)).astype(np.int32))
    ref = SIM["qsa_union_prep_pd"](gb, lbt)
    for b, d in ((True, 0), (False, 0), (True, 16), (False, 16)):
        rec, ucnt = TU.Sim(UK.prep_variant(UK.PREP_LOOKUP, barrier=b, delay=d))[2](gb, lbt)
        assert torch.equal(rec, ref[0]) and torch.equal(ucnt, ref[1]), (b, d)


# ----------------------------------------------------------------------------- plan
@pytest.mark.parametrize("KT", [1024, 2048])
def test_window_plan_bases(KT):
    """pbase [1, W]: equal entries give the one-window plan's outputs bit for bit; distinct entries keep recG / metaF /
    n_iter and give tile t's V tiles at base pbase[t // NTw] + 10 t (python model, `test_qsa_union_pd._vtile`)."""
    rng = np.random.default_rng(KT + 70)
    U, NSUB = UK.RINGS[KT], KT // 512
    W, NTw, NL = 4, 4, 4096
    NTP = W * NTw
    _, _, K, RT = UK.prep_geometry(NTP * 10, NL)
    ucnt = rng.integers(0, K + 1, NTP).astype(np.int32)
    ucnt[0], ucnt[1], ucnt[-1] = K, 0, 1
    rec = np.zeros((NTP, RT * 128, 2), np.int64)
    rec[..., 0] = rng.integers(0, 1 << 24, (NTP, RT * 128))
    rec[..., 1] = (rng.integers(0, NL, (NTP, RT * 128)) << 10) | rng.integers(0, 1024, (NTP, RT * 128))
    rec = torch.from_numpy(rec.reshape(NTP * RT, 256).astype(np.int32))
    uc = torch.from_numpy(ucnt).view(-1, 1)
    geom = UP.geom_arg(2, KT, "cpu")
    plan = SIM["qsa_union_plan_pd"]
    one = plan(rec, uc, torch.tensor([[4000.0]]), geom)
    same = plan(rec, uc, torch.full((1, W), 4000.0), geom)
    assert all(torch.equal(a, b) for a, b in zip(one, same))
    pb = [16000.0 - 32, -288.0 - 40, 3.0 - 80, 9000.0 - 120]             # prel of window v's row 0 - 10 v NTw
    recG, metaF, Vf, n_iter = plan(rec, uc, torch.tensor([pb]), geom)
    assert torch.equal(recG, one[0]) and torch.equal(metaF, one[1]) and torch.equal(n_iter, one[3])
    NJ, TMX, NIT, KF = UK.plan_geometry(NTP, RT, U, NSUB)
    want, n = TU._plan_model(ucnt.tolist(), RT, U, NSUB)
    recT = rec.numpy().reshape(NTP * TMX, NSUB * 128, 2)
    nck = min(-(-(n + 3) * U // 128), KF // 128)
    seen = 0.0
    for p in range(2):
        rows = np.array([w[0] for w in want[p]])[:nck * 128]
        vf = Vf.float().numpy()[p * KF:p * KF + nck * 128]
        for k in list(range(0, nck * 128, 5)) + [nck * 128 - 1]:
            t = want[p][k][1]
            vt = TU._vtile(recT[rows[k]][:, 1], pb[t // NTw] + 10 * t, NSUB)
            assert np.array_equal(vf[k].reshape(10, -1), vt), (p, k, t)
            seen += vt.sum()
    assert seen > 0


# ----------------------------------------------------------------------------- kernels end to end
def _pools(C, g, extra=40):
    LB = C // 64
    nblk = LB + extra
    return {k: torch.randn(nblk, 32, 1, 256, generator=g).to(torch.bfloat16) for k in ("k", "v")}, nblk


def _windows(C, Tw, starts, shard_i, g, nblk, split=False, one_table=False):
    """Per window: lbt [LB] int32, positions [Tw], the group bias [Tw, NL] (`union_selection` / `halves_selection`)."""
    NL, LB = C // 8, C // 64
    sh = torch.tensor([shard_i])
    base = (torch.randperm(nblk - 1, generator=g)[:LB] + 1).to(torch.int32)
    out = []
    for v, st in enumerate(starts):
        lbt = base.clone() if one_table else (torch.randperm(nblk - 1, generator=g)[:LB] + 1).to(torch.int32)
        lbt[3 + v] = nblk - 1
        pos = torch.arange(st, st + Tw)
        sel = (UP.halves_selection if split else UP.union_selection)(pos.view(1, Tw), sh, NL, 2, seed=st + v)
        out.append((lbt, pos, UP.group_bias_ks(sel, pos.view(1, Tw), sh, 2)))
    return out


@pytest.mark.parametrize("W,Tw,starts,shard", [
    (4, 40, (32768 - 40 - 3 * 1009, 13, 16389, 32768 - 40), 1),
    (4, 40, (32768 - 40 - 3 * 1009, 13, 16389, 32768 - 40), 0),
    (2, 45, (20001, 32768 - 45), 1)])
def test_chunk_partials_equal_window_partials(ks2, W, Tw, starts, shard):
    """`union_kernel_outputs_chunk` (glue + W-window prep / plan + attention) at C 32,768 = the one-window kernels of
    each window (`qsa_union_pd.union_kernel_outputs`), o / m / l bit for bit on every real row."""
    C = 32768
    g = torch.Generator().manual_seed(W * Tw + shard)
    cache, nblk = _pools(C, g)
    ws = _windows(C, Tw, starts, shard, g, nblk)
    T = W * Tw
    sh = torch.tensor([shard])
    q12 = torch.randn(T, 12, 256, generator=g).to(torch.bfloat16)
    lbt = torch.stack([w[0] for w in ws])
    pos = torch.cat([w[1] for w in ws])
    gb = torch.cat([w[2] for w in ws], 0)
    o, m, l = CK.union_kernel_outputs_chunk(q12, cache["k"], cache["v"], lbt, pos, gb, sh, W, 2, kernels=SIM,
                                            **BUILD)
    _, NTw, NTP = CK.chunk_geometry(T, W)
    assert o.shape[0] == NTP + 2                                         # syncpk's per-program sink rows
    keys = 0
    for v, (lb, p, b) in enumerate(ws):
        wo, wm, wl = UP.union_kernel_outputs(q12[v * Tw:(v + 1) * Tw], cache["k"], cache["v"], lb.view(1, -1),
                                             p.view(1, -1), b, sh, 2, kernels=SIM, **BUILD)
        r0 = UK.TR * NTw * v
        for a, b_, sh_ in ((o, wo, (-1, 12, 256)), (m, wm, (-1, 12)), (l, wl, (-1, 12))):
            assert torch.equal(a.reshape(sh_)[r0:r0 + Tw], b_.reshape(sh_)[:Tw]), (v, sh_)
        keys += int((wl.reshape(-1, 12)[:Tw] > 0).sum())
    assert keys > 0


def _standins():
    ag = lambda t: torch.cat([t] * 2, 0)  # noqa: E731
    rs = lambda t: t[: t.shape[0] // 2] * 1.0  # noqa: E731
    return ag, rs


def test_chunk_back_equals_the_window_backs(ks2, monkeypatch):
    """`prefill_back_chunk` (impl union_pd at C 32,768) = per window `qsa_sharded.prefill_back` concatenated: the
    attention bit for bit, the output bit for bit (o_proj over T rows and per window: CHUNK_OPROJ both forms)."""
    monkeypatch.setattr(UP, "_JIT", TU.SIMS)
    C, W, Tw, shard = 32768, 4, 40, 1
    g = torch.Generator().manual_seed(71)
    cache, nblk = _pools(C, g)
    ws = _windows(C, Tw, (C - 40 - 2018, 13, 16389, C - 40), shard, g, nblk)
    T = W * Tw
    sh = torch.tensor([shard])
    ag, rs = _standins()
    q = (torch.randn(T, 6, 256, generator=g) * 2).to(torch.bfloat16)
    gate = torch.randn(T, 6, 256, generator=g).to(torch.bfloat16)
    o_w = (torch.randn(2560, 6 * 256, generator=g) * 0.02).to(torch.bfloat16)
    lbt = torch.stack([w[0] for w in ws])
    pos = torch.cat([w[1] for w in ws])
    groups = torch.cat([w[2] for w in ws], 0)[None]
    valid = torch.zeros(1, T, 4)
    assert CK.chunk_back_ok(C, "union_pd") and not CK.chunk_back_ok(C, "auto")
    attn = CK.chunk_back_attn(q, groups, cache, pos, lbt, sh, ag=ag, rs=rs, W=W)
    want_attn = torch.cat([SH.attention_union_pd(q[v * Tw:(v + 1) * Tw][None], cache, lbt[v:v + 1],
                                                 pos[v * Tw:(v + 1) * Tw].view(1, -1),
                                                 groups[:, v * Tw:(v + 1) * Tw], sh, ag, rs)[0] for v in range(W)], 0)
    assert CK.bits_equal(attn, want_attn)
    want = torch.cat([SH.prefill_back(q[v * Tw:(v + 1) * Tw], gate[v * Tw:(v + 1) * Tw],
                                      groups[:, v * Tw:(v + 1) * Tw], valid[:, v * Tw:(v + 1) * Tw], cache,
                                      pos[v * Tw:(v + 1) * Tw], lbt[v], sh, o_w, ag=ag, rs=rs, attn_impl="union_pd")
                      for v in range(W)], 0)
    for oproj in ("chunk", "window"):
        got = CK.prefill_back_chunk(q, gate, groups, valid, cache, pos, lbt, sh, o_w, ag=ag, rs=rs, window=Tw,
                                    attn_impl="union_pd", oproj=oproj)
        assert CK.bits_equal(got, want), oproj
    # below the union's buckets (and impl "auto") the chunk back is the window backs
    monkeypatch.setattr(SH, "UNION_PD_MIN_C", 65536)
    assert not CK.chunk_back_ok(C, "union_pd")


def test_split_chunk_back_equals_the_split_window_backs(ks2, monkeypatch):
    """At C 262,144 (`union_pd_split`): `prefill_back_chunk_h0` / `_h1` (two regions over the W windows) = per window
    `qsa_sharded.prefill_back_h0` / `_h1`, the output bit for bit; a window straddling C / 2 (half 1's pbase
    negative on its first rows) and a deep one, separate tables."""
    monkeypatch.setattr(UP, "_JIT", TU.SIMS)
    C, W, Tw, shard = 262144, 2, 40, 0
    assert SH.union_pd_split(C)
    g = torch.Generator().manual_seed(72)
    cache, nblk = _pools(C, g)
    ws = _windows(C, Tw, (C // 2 - 13, C - 40), shard, g, nblk, split=True)
    T = W * Tw
    sh = torch.tensor([shard])
    ag, rs = _standins()
    q = (torch.randn(T, 6, 256, generator=g) * 2).to(torch.bfloat16)
    gate = torch.randn(T, 6, 256, generator=g).to(torch.bfloat16)
    o_w = (torch.randn(2560, 6 * 256, generator=g) * 0.02).to(torch.bfloat16)
    lbt = torch.stack([w[0] for w in ws])
    pos = torch.cat([w[1] for w in ws])
    groups = torch.cat([w[2] for w in ws], 0)[None]
    h0 = CK.prefill_back_chunk_h0(q, groups, cache, pos, lbt, sh, ag=ag, window=Tw)
    got = CK.prefill_back_chunk_h1(*h0, gate, groups, cache, pos, lbt, sh, o_w, ag=ag, rs=rs, window=Tw)
    want = []
    for v in range(W):
        sl = slice(v * Tw, (v + 1) * Tw)
        w0 = SH.prefill_back_h0(q[sl], groups[:, sl], cache, pos[sl], lbt[v], sh, ag=ag)
        want.append(SH.prefill_back_h1(*w0, gate[sl], groups[:, sl], cache, pos[sl], lbt[v], sh, o_w, ag=ag, rs=rs))
    assert CK.bits_equal(got, torch.cat(want, 0))


def _pad_picks(C, Tw, starts, shard_i, seed):
    """Per window, the group bias [Tw, NL] of ~512 random complete visible groups per row (`qsa_union_pd.
    _pad_rows_check`'s pads, `qsa_chunk_pd.chunk_pad_bits`): two seeds move the tail tile's union, unmasked."""
    NL = C // 8
    sh = torch.tensor([shard_i])
    gid = UP.local_group_ids_ks(NL, sh, 2).long()
    out = []
    for v, st in enumerate(starts):
        pos = torch.arange(st, st + Tw)
        vis = 4 * gid[None, :] + 3 <= pos.view(Tw, 1)
        r = torch.rand(Tw, NL, generator=torch.Generator().manual_seed(seed + v))
        out.append(UP.group_bias_ks(vis & (r < 512.0 / vis.sum(-1, keepdim=True).clamp_min(1)), pos.view(1, Tw), sh,
                                    2))
    return out


def test_chunk_pad_mask_equals_the_window_pad_masks(ks2, monkeypatch):
    """Plan 62 (g) on the chunk back, simulated kernels, C 32,768, 4 windows of 40 rows with 40 / 31 / 7 / 0 real
    rows (seq_end = start + n per window; every row random visible picks, `_pad_picks`): `union_kernel_outputs_chunk`
    with seq_end [W] = each window's `qsa_union_pd.union_kernel_outputs` with its own seq_end, o / m / l bit for bit on
    every row; the real rows bitwise again under another pad selection, while unmasked the partial windows' last
    real tiles follow the pads (the control); pad rows empty; `prefill_back_chunk` with seq_end = the window backs
    with theirs, bit for bit."""
    monkeypatch.setattr(UP, "_JIT", TU.SIMS)
    C, W, Tw, shard = 32768, 4, 40, 1
    n = [40, 31, 7, 0]
    starts = (C - 40 - 3 * 1009, C - 40 - 2 * 1013, 16389, C - 40)
    g = torch.Generator().manual_seed(73)
    cache, nblk = _pools(C, g)
    ws = _windows(C, Tw, starts, shard, g, nblk)
    T = W * Tw
    sh = torch.tensor([shard])
    q12 = (torch.randn(T, 12, 256, generator=g) * 2).to(torch.bfloat16)
    lbt = torch.stack([w[0] for w in ws])
    pos = torch.cat([w[1] for w in ws])
    real = torch.cat([torch.arange(Tw) < nw for nw in n])
    gb_real = torch.cat(_pad_picks(C, Tw, starts, shard, 4001), 0)     # real rows: picks too (every row selects)
    gb_a, gb_b = (torch.where(real.view(T, 1), gb_real, torch.cat(_pad_picks(C, Tw, starts, shard, sd), 0))
                  for sd in (5003, 6007))
    se = torch.tensor([s0 + nw for s0, nw in zip(starts, n)])

    def rows(o, m, l):  # the kernel's tiles -> the windows' rows: o [T, 12, 256], m / l [T, 12]
        return [CK.chunk_real_rows(o.reshape(-1, 12, 256), T, W)] + [CK.chunk_real_rows(x.reshape(-1, 12), T, W)
                                                                     for x in (m, l)]

    def run(gb, seq_end=None):
        return rows(*CK.union_kernel_outputs_chunk(q12, cache["k"], cache["v"], lbt, pos, gb, sh, W, 2, kernels=SIM,
                                                   seq_end=seq_end, **BUILD))
    ma, mb = run(gb_a, se), run(gb_b, se)
    for v in range(W):
        sl = slice(v * Tw, (v + 1) * Tw)
        wo = UP.union_kernel_outputs(q12[sl], cache["k"], cache["v"], lbt[v:v + 1], pos[sl].view(1, -1), gb_a[sl], sh,
                                     2, kernels=SIM, seq_end=se[v:v + 1], **BUILD)
        for a, b_ in zip(ma, (wo[0].reshape(-1, 12, 256)[:Tw], wo[1].reshape(-1, 12)[:Tw], wo[2].reshape(-1, 12)[:Tw])):
            assert torch.equal(a[sl], b_), v
    for a, b_ in zip(ma, mb):
        assert torch.equal(a[real], b_[real])
    o, m, l = ma
    assert bool((m[~real] <= -1e28).all()) and float(l[~real].abs().sum()) == 0.0 and float(o[~real].abs().sum()) == 0
    ua, ub = run(gb_a), run(gb_b)                                       # the control: unmasked, the pads matter
    diff = [r for r in range(T) if real[r] and not all(torch.equal(x[r], y[r]) for x, y in zip(ua, ub))]
    tail = range(Tw + (31 - 1) // UK.TR * UK.TR, Tw + 31)                # window 1's last real tile
    tail7 = range(2 * Tw, 2 * Tw + 7)
    assert diff and set(diff) <= set(tail) | set(tail7), diff
    # the whole back: the chunk with seq_end [W] = the window backs with theirs
    ag, rs = _standins()
    q = (torch.randn(T, 6, 256, generator=g) * 2).to(torch.bfloat16)
    gate = torch.randn(T, 6, 256, generator=g).to(torch.bfloat16)
    o_w = (torch.randn(2560, 6 * 256, generator=g) * 0.02).to(torch.bfloat16)
    valid = torch.zeros(1, T, 4)
    got = CK.prefill_back_chunk(q, gate, gb_a[None], valid, cache, pos, lbt, sh, o_w, ag=ag, rs=rs, window=Tw,
                                attn_impl="union_pd", oproj="window", seq_end=se)
    want = torch.cat([SH.prefill_back(q[v * Tw:(v + 1) * Tw], gate[v * Tw:(v + 1) * Tw],
                                      gb_a[None, v * Tw:(v + 1) * Tw], valid[:, v * Tw:(v + 1) * Tw], cache,
                                      pos[v * Tw:(v + 1) * Tw], lbt[v], sh, o_w, ag=ag, rs=rs, attn_impl="union_pd",
                                      seq_end=se[v:v + 1]) for v in range(W)], 0)
    assert CK.bits_equal(got, want)


def test_split_chunk_pad_mask_equals_the_split_window_masks(ks2, monkeypatch):
    """Plan 62 (g) on the chunk back's split halves at C 262,144: `prefill_back_chunk_h0` / `_h1` with seq_end [W] =
    per window `qsa_sharded.prefill_back_h0` / `_h1` with its own, bit for bit; windows deep in half 1 (both halves'
    unions see the pads), 40 and 31 real rows; the real rows bitwise again under another pad selection (the mask is
    applied once on the full-width bias at the rows' own positions, before half 1's shift)."""
    monkeypatch.setattr(UP, "_JIT", TU.SIMS)
    C, W, Tw, shard = 262144, 2, 40, 1
    n = [40, 31]
    starts = (C - 40 - 2 * 1013, C - 40 - 1013)
    g = torch.Generator().manual_seed(74)
    cache, nblk = _pools(C, g)
    ws = _windows(C, Tw, starts, shard, g, nblk, split=True)
    T = W * Tw
    sh = torch.tensor([shard])
    ag, rs = _standins()
    q = (torch.randn(T, 6, 256, generator=g) * 2).to(torch.bfloat16)
    gate = torch.randn(T, 6, 256, generator=g).to(torch.bfloat16)
    o_w = (torch.randn(2560, 6 * 256, generator=g) * 0.02).to(torch.bfloat16)
    lbt = torch.stack([w[0] for w in ws])
    pos = torch.cat([w[1] for w in ws])
    real = torch.cat([torch.arange(Tw) < nw for nw in n])
    gb_a = torch.cat([w[2] for w in ws], 0)
    other = [UP.group_bias_ks(UP.halves_selection(pos[v * Tw:(v + 1) * Tw].view(1, Tw), sh, C // 8, 2, seed=911 + v),
                              pos[v * Tw:(v + 1) * Tw].view(1, Tw), sh, 2) for v in range(W)]
    gb_b = torch.where(real.view(T, 1), gb_a, torch.cat(other, 0))
    se = torch.tensor([s0 + nw for s0, nw in zip(starts, n)])

    def chunk(gb):
        h0 = CK.prefill_back_chunk_h0(q, gb[None], cache, pos, lbt, sh, ag=ag, window=Tw, seq_end=se)
        return CK.prefill_back_chunk_h1(*h0, gate, gb[None], cache, pos, lbt, sh, o_w, ag=ag, rs=rs, window=Tw,
                                        oproj="window", seq_end=se)
    got = chunk(gb_a)
    want = []
    for v in range(W):
        sl = slice(v * Tw, (v + 1) * Tw)
        w0 = SH.prefill_back_h0(q[sl], gb_a[None, sl], cache, pos[sl], lbt[v], sh, ag=ag, seq_end=se[v:v + 1])
        want.append(SH.prefill_back_h1(*w0, gate[sl], gb_a[None, sl], cache, pos[sl], lbt[v], sh, o_w, ag=ag, rs=rs,
                                       seq_end=se[v:v + 1]))
    assert CK.bits_equal(got, torch.cat(want, 0))
    assert CK.bits_equal(got[real], chunk(gb_b)[real])


# ----------------------------------------------------------------------------- startup self-test
def test_self_test_on_simulated_kernels(ks2, monkeypatch):
    """`chunk_back_self_test` at T 80 = 2 x 40 on the simulated kernels: both one-pass cases at the widest served
    one-pass context (65,536 here), bitwise and repeatable; its pools zero after."""
    monkeypatch.setattr(UP, "_JIT", TU.SIMS)
    pools = []
    real = Q.new_cache

    def keep(*a, **k):
        c = real(*a, **k)
        pools.append(c)
        return c
    monkeypatch.setattr(Q, "new_cache", keep)
    st = CK.chunk_back_self_test("cpu", 80, 2, (16384, 32768, 65536), log=lambda *a: None, reps=2)
    assert set(st) == {"65536_segments", "65536_chunk"}
    assert all(s == {"attn": "bitwise", "out": "bitwise", "reps": 2} for s in st.values()), st
    assert not any(bool(pools[0][k].any()) for k in ("k", "v"))
    assert CK.chunk_back_self_test("cpu", 80, 2, (16384,), log=lambda *a: None) == {}


def test_self_test_two_halves_on_simulated_kernels(ks2, monkeypatch):
    """The split bucket's cases ("mixed", "straddle") at C 262,144, T 80 = 2 x 40, bitwise and repeatable."""
    monkeypatch.setattr(UP, "_JIT", TU.SIMS)
    st = CK.chunk_back_self_test("cpu", 80, 2, (262144,), log=lambda *a: None, reps=2)
    assert set(st) == {"262144_mixed", "262144_straddle"}, st


def test_self_test_pad_rows_on_simulated_kernels(ks2, monkeypatch):
    """Plan 62 (g): `chunk_back_self_test(pad_rows=True)` at T 160 = 4 x 40 adds the partial-window case (40 / 31 / 7
    / 0 real rows): the masked chunk = the masked window backs, real rows pad-invariant, repeatable; at C 262,144
    (T 80 = 2 x 40: 40 / 31) through the two split regions; with the mask taken out (both sides unmasked) it fails
    on the pads' second selection."""
    monkeypatch.setattr(UP, "_JIT", TU.SIMS)
    assert CK.chunk_pad_case(160, 4, 32768)[1] == [40, 31, 7, 0] and CK.chunk_pad_case(40, 1, 32768)[1] == [31]
    st = CK.chunk_back_self_test("cpu", 160, 4, (32768,), log=lambda *a: None, reps=2, pad_rows=True)
    assert set(st) == {"32768_segments", "32768_chunk", "32768_partial"}, st
    assert st["32768_partial"] == {"real_rows": [40, 31, 7, 0], "attn": "bitwise, pad-invariant",
                                   "out": "bitwise, pad-invariant", "reps": 2}, st
    st = CK.chunk_back_self_test("cpu", 80, 2, (262144,), log=lambda *a: None, reps=2, pad_rows=True)
    assert set(st) == {"262144_mixed", "262144_straddle", "262144_partial"}, st
    assert st["262144_partial"]["real_rows"] == [40, 31] and st["262144_partial"]["reps"] == 2
    monkeypatch.setattr(UP, "pad_rows_unselected", lambda gb, positions, seq_end, form=None: gb)
    with pytest.raises(RuntimeError, match=r"partial windows.*real rows' attn differs under another pad selection"):
        CK.chunk_back_self_test("cpu", 160, 4, (32768,), log=lambda *a: None, reps=2, pad_rows=True)


def test_self_test_pad_rows_row_form_on_simulated_kernels(ks2, monkeypatch):
    """The row mask form served (`qsa_union_pd.PAD_MASK_FORM` "rows", FLASHNEXT_PAD_MASK_FORM=rows): the self-test
    first checks both forms against the host mask (`pad_mask_self_test`), then passes every case in the row form (the
    partial windows bitwise the window backs, pad-invariant); a wrong row form fails it before the regions run."""
    monkeypatch.setattr(UP, "_JIT", TU.SIMS)
    monkeypatch.setattr(UP, "PAD_MASK_FORM", "rows")
    st = CK.chunk_back_self_test("cpu", 160, 4, (32768,), log=lambda *a: None, reps=2, pad_rows=True)
    assert set(st) == {"32768_segments", "32768_chunk", "pad_mask", "32768_partial"}, st
    assert st["pad_mask"] == {"wt": "bitwise", "rows": "bitwise"}, st
    assert st["32768_partial"]["attn"] == "bitwise, pad-invariant", st
    st = CK.chunk_back_self_test("cpu", 80, 2, (262144,), log=lambda *a: None, reps=2, pad_rows=True)
    assert set(st) == {"262144_mixed", "262144_straddle", "pad_mask", "262144_partial"}, st
    real = UP.pad_rows_unselected

    def shifted(gb, positions, seq_end, form=None):  # the row form off by one window
        if (form or UP.PAD_MASK_FORM) == "rows":
            seq_end = torch.roll(seq_end.reshape(-1), 1)
        return real(gb, positions, seq_end, form=form)
    monkeypatch.setattr(UP, "pad_rows_unselected", shifted)
    with pytest.raises(RuntimeError, match=r"pad mask self-test failed \(form 'rows'"):
        CK.chunk_back_self_test("cpu", 160, 4, (32768,), log=lambda *a: None, reps=2, pad_rows=True)


def test_self_test_catches_a_window_base_error(ks2, monkeypatch):
    """A planted error in window 1's pbase (+1 position) fails the self-test, naming the case and the attention."""
    monkeypatch.setattr(UP, "_JIT", TU.SIMS)
    real = CK.chunk_glue

    def bad(*a, **k):
        gb, lb, qx, pbase = real(*a, **k)
        return gb, lb, qx, pbase + torch.tensor([[0.0, 1.0]])
    monkeypatch.setattr(CK, "chunk_glue", bad)
    with pytest.raises(RuntimeError, match=r"self-test failed \(segments.*attn"):
        CK.chunk_back_self_test("cpu", 80, 2, (32768,), log=lambda *a: None, reps=2)


def test_self_test_catches_a_run_to_run_difference(ks2, monkeypatch):
    """A chunk merge that changes one row's bits from its second run on fails the repeatability check."""
    monkeypatch.setattr(UP, "_JIT", TU.SIMS)
    real, calls = CK.union_merge_chunk, []

    def flaky(*a, **k):
        out = real(*a, **k)
        calls.append(1)
        if len(calls) > 1:   # run 0 of the chunk region (the comparison's) is clean, run 1 is not
            out = out.clone()
            out[25] = out[25] * 1.5                                       # a row with keys (tile 2)
        return out
    monkeypatch.setattr(CK, "union_merge_chunk", flaky)
    with pytest.raises(RuntimeError, match=r"repeatability\): run 1 output 0 differs from run 0 on 1 rows"):
        CK.chunk_back_self_test("cpu", 80, 2, (32768,), log=lambda *a: None, reps=3)


# ----------------------------------------------------------------------------- lowering
def _lower(fn, args, d, neff):
    """`test_qsa_union_pd.lower` for given numpy operands: MLIR (no DMA skipping out of bounds), the BIR checks, the
    NEFF; -> per-program instruction counts (neff) or {}."""
    from dataclasses import replace

    from nki.framework.compiled import CompileKernel, compile_kernel_to_nir

    cwd = os.getcwd()
    os.chdir(d)
    try:
        k = nki.jit()(fn)[2]._to_subclass(CompileKernel, _invocation_frame=sys._getframe(0))
        opts = replace(k._compile_opts(), artifacts_dir=str(d), output_path=str(d / "kernel.neff"))
        nir = compile_kernel_to_nir(k, inputs=k._bind_args(args, {}), compile_opts=opts,
                                    frontend=k._frontend_cls(enable_backend_opt=k._enable_backend_opt),
                                    enable_cache=False)
        mlir = (d / "module.mlir").read_text()
        assert "oob_is_err=false" not in mlir
        colz = list(d.glob("*.colz"))
        assert len(colz) == 1, colz
        bad, _ = TU._bir_problems(colz[0])
        assert not any(bad.values()), bad
        if not neff:
            return {}
        from nki.compiler.ncc_driver import compile_bir_to_neff

        ck = compile_bir_to_neff(opts, nir, [], [], [])
        assert os.path.getsize(ck.neff_path) > 0
        return TU.neff_counts(d, per_program=True)
    finally:
        os.chdir(cwd)


@pytest.mark.parametrize("name,C", [("qsa_union_prep_pd", 131072), ("qsa_union_prep_pd", 65536),
                                    ("qsa_union_plan_pd", 131072)])
def test_window_kernels_compile(name, C, tmp_path):
    """The engine's chunk shapes (T 2048 = 4 x 512: 208 tiles): the W-window prep (C / 8 groups, lbt [4, C / 64]) and
    plan (pbase [1, 4]) lower and compile. The prep's programs run equal instruction counts opcode for opcode; the
    plan's differ only as the one-window plan's at the same tiles do (program 0 alone writes n_iter): the window
    bases add the same instructions to both (the campaign rule: LNC2 programs run identical trip counts)."""
    pytest.importorskip("neuronxcc")
    import ml_dtypes

    T, W, NL = 2048, 4, C // 8
    _, NTw, NTP = CK.chunk_geometry(T, W)
    _, _, K, RT = UK.prep_geometry(T // W, NL)
    U, NSUB = UK.RINGS[1024], 2
    if name == "qsa_union_prep_pd":
        args = (np.zeros((T, NL), ml_dtypes.bfloat16), np.zeros((W, NL // 8), np.int32))
        per = _lower(getattr(UK, name), args, tmp_path, neff=True)
        assert len(per) == 2 and per[0] == per[1], per
        return

    def plan_args(nw):
        return (np.zeros((NTP * RT, 256), np.int32), np.zeros((NTP, 1), np.int32), np.zeros((1, nw), np.float32),
                np.zeros((2, U, NSUB), np.int32))
    (tmp_path / "w1").mkdir()
    (tmp_path / "w4").mkdir()
    one = _lower(UK.qsa_union_plan_pd, plan_args(1), tmp_path / "w1", neff=True)
    per = _lower(UK.qsa_union_plan_pd, plan_args(W), tmp_path / "w4", neff=True)
    assert len(per) == 2 and len(one) == 2

    def delta(a, b):  # per opcode, the compiler's semaphores aside (scheduling, not the kernel's work)
        return {k: a.get(k, 0) - b.get(k, 0) for k in set(a) | set(b)
                if a.get(k, 0) != b.get(k, 0) and k != "EVENT_SEMAPHORE"}
    assert delta(per[0], per[1]) == delta(one[0], one[1]), (per, one)
    # per program: 3 window compares (tensor_scalar), the 3 differences' subtract + 3 adds, pbase[0]'s copy
    assert delta(per[0], one[0]) == delta(per[1], one[1]) == {"TENSOR_SCALAR": 3, "TENSOR_TENSOR": 4, "COPY": 1}
