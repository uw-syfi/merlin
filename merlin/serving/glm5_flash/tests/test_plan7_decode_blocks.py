"""Plan 7 (CPU): the decode block regions (`engine.DECODE_BLOCKS`, `decode_blocks.r_block_decode`) run every layer's
own decode body in the same order as the per-layer regions (`r_layer_kda_decode` / `r_layer_dsa`): on CPU (eager torch,
real mHC torch ops, the attention / FFN partials replaced by deterministic stand-ins that also write the pools) the
final streams and the pools are bitwise equal, the layers group as K K K | D K K K | ... | D K, and blocks of one
pattern share one compiled function. The device's regrouped graphs may round differently: that is the device job's
question (ids bitwise).

Plan 5 (glm-gpu-01, engine.DECODE_FOLD_POST): with each FFN's hc_post folded into the next layer's attention entry
(`mhc.hc_post_pre_norm`, also across block seams: the blocks pass (y, s, cf2)), the streams and pools stay bitwise the
per-layer regions', one hc_post per step remains (the last layer's), and the block regions are named per seam role."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.glm5_flash.neuron.engine import decode_blocks as DB
from merlin.serving.glm5_flash.neuron.engine import engine as E
from merlin.serving.glm5_flash.neuron.ops import mhc

D, H, N = 256, 4, 40  # hidden, hc streams, rows (> the decode mHC kernel size: the torch mHC path on CPU)
LAYERS = list(range(13))
DSA = {3, 7, 11}  # GLM-5.3-Flash's pattern: K K K, then D K K K ..., ending D K


def _hc(g):
    def one():
        return {"fn": (torch.randn(24, H * D, generator=g) * 0.02).to(torch.bfloat16),
                "base": torch.randn(24, generator=g) * 0.1, "scale": torch.rand(3, generator=g) + 0.5}

    return {"attn": one(), "ffn": one(), "in_norm": (1 + 0.1 * torch.randn(D, generator=g)).to(torch.bfloat16),
            "post_norm": (1 + 0.1 * torch.randn(D, generator=g)).to(torch.bfloat16)}


@pytest.fixture
def fake(monkeypatch):
    g = torch.Generator().manual_seed(7)
    w = {L: {"hc": _hc(g), "attn": {"wa": torch.randn(D, D, generator=g) * 0.05},
             "ffn": {"wf": torch.randn(D, D, generator=g) * 0.05}} for L in LAYERS}
    for L in LAYERS[1:]:  # layer 0: a dense FFN layer (no router: `engine._keep` gives it no validity)
        w[L]["ffn"]["gate"] = None
    calls = []

    def attn_kda(streams, w_, conv, ssm, slots, mix, eps, hc=None):  # plan 5: hc = (hn, cf) from the folded entry
        hn, cf = hc or mhc.hc_pre_norm(streams, w_["hc"]["attn"], w_["hc"]["in_norm"], eps, mix_dtype=mix)
        y = hn.float() @ w_["attn"]["wa"] + ssm[slots].sum()  # reads its pool, then updates it in place
        ssm[slots] += y.sum()
        calls.append(("kda", conv.data_ptr()))
        return y, cf

    def attn_dsa(streams, w_, lat, ik, ig, pk, slots, start, nv, B, T, Cb, mix, eps, own_rows=None, hc=None):
        hn, cf = hc or mhc.hc_pre_norm(streams, w_["hc"]["attn"], w_["hc"]["in_norm"], eps, mix_dtype=mix)
        y = torch.tanh(hn.float() @ w_["attn"]["wa"] + lat[slots].float().sum())
        lat[slots] = y[:2, :1].to(lat.dtype)
        calls.append(("dsa", lat.data_ptr(), B, T, Cb))
        return y, cf

    def core(hn, w_, impl, own_route=False, keep_own=None, keep_all=None):  # i15 plan 2: + the rows' validity
        calls.append(("core", impl, own_route, keep_own is None, None if keep_all is None else keep_all.data_ptr()))
        out = torch.sin(hn.float() @ w_["ffn"]["wf"])
        return out if keep_all is None else out * keep_all  # a padded row's routed part drops out

    monkeypatch.setattr(E, "_attn_kda_decode", attn_kda)
    monkeypatch.setattr(E, "_attn_dsa", attn_dsa)
    monkeypatch.setattr(E, "_ffn_core", core)
    eng = object.__new__(E.Engine)
    eng.ecfg = SimpleNamespace(mix_dtype="bf16", ffn_impl="auto")
    eng.cfg = SimpleNamespace(rms_norm_eps=1e-5, is_dsa=lambda L: L in DSA)
    eng.layers, eng.w = LAYERS, w

    def pools():
        eng.conv = {L: torch.zeros(4, 2) for L in LAYERS if L not in DSA}
        eng.ssm = {L: torch.zeros(4) for L in LAYERS if L not in DSA}
        eng.lat = {L: torch.zeros(4, 1, dtype=torch.bfloat16) for L in DSA}
        eng.ik = eng.ig = eng.pk = {L: None for L in DSA}

    eng._fn = {}
    eng._compiled = lambda name, fn: fn  # eager
    eng._throttle = lambda pend, out: pend.append(out)
    meta = {"slots": torch.tensor([1, 2]), "start": torch.tensor([5, 5]), "n_valid": torch.tensor([1, 1]), "B": 16,
            "T": 1, "C": 8704}
    s0 = torch.randn(N, H, D, generator=g).to(torch.bfloat16)
    return eng, meta, s0, calls, pools


def _run(eng, meta, s0, pools, blocks, monkeypatch, fold=True):
    monkeypatch.setattr(E, "DECODE_BLOCKS", blocks)
    monkeypatch.setattr(E, "DECODE_FOLD_POST", fold)
    pools()
    out = eng._layers(s0, "decode", meta, deque())
    return out, (eng.ssm, eng.lat)


@pytest.mark.parametrize("fold", [False, True])
def test_blocks_bitwise_per_layer(fake, monkeypatch, fold):
    eng, meta, s0, calls, pools = fake
    ref, (ssm0, lat0) = _run(eng, meta, s0, pools, False, monkeypatch)
    ref_calls = [c[0] if c[0] != "dsa" else c[2:] for c in calls]
    calls.clear()
    new, (ssm1, lat1) = _run(eng, meta, s0, pools, True, monkeypatch, fold)
    assert torch.equal(new, ref) and new.dtype == torch.bfloat16 and new.shape == s0.shape
    assert all(torch.equal(ssm0[L], ssm1[L]) for L in ssm0) and all(torch.equal(lat0[L], lat1[L]) for L in lat0)
    assert [c[0] if c[0] != "dsa" else c[2:] for c in calls] == ref_calls  # same bodies, same order, same DSA meta
    # each layer's own pool
    kda_ptrs = [c[1] for c in calls if c[0] == "kda"]
    assert kda_ptrs == [eng.conv[L].data_ptr() for L in LAYERS if L not in DSA]


@pytest.mark.parametrize("fold", [False, True])
def test_segments_and_regions(fake, monkeypatch, fold):
    eng, meta, s0, _, pools = fake
    assert DB.segments(LAYERS, eng.cfg.is_dsa) == [("KKK", (0, 1, 2)), ("DKKK", (3, 4, 5, 6)), ("DKKK", (7, 8, 9, 10)),
                                                   ("DK", (11, 12))]
    seen = []
    orig = eng._compiled
    eng._compiled = lambda name, fn: (seen.append(name), orig(name, fn))[1]
    _run(eng, meta, s0, pools, True, monkeypatch, fold)
    if fold:  # plan 5: first block (streams in, carry out), middle ones (carry in / out), last (carry in, streams out)
        assert seen == ["dblk_KKK_fold10", "dblk_DKKK_fold00", "dblk_DKKK_fold00", "dblk_DK_fold01"]
    else:
        assert seen == ["dblk_KKK", "dblk_DKKK", "dblk_DKKK", "dblk_DK"]


def test_fold_leaves_one_hc_post_per_step(fake, monkeypatch):
    """Plan 5: the per-layer regions run one FFN hc_post per layer; the folded blocks one per step (the last layer's),
    and one fused hc_post_pre_norm per layer for each of the attention entries after the first (on top of the FFN
    entries' one per layer)."""
    eng, meta, s0, _, pools = fake
    n = {"post": 0, "post_pre": 0}
    post, post_pre = mhc.hc_post_cf, mhc.hc_post_pre_norm

    def count(k, fn):
        def f(*a, **kw):
            n[k] += 1
            return fn(*a, **kw)
        return f

    monkeypatch.setattr(mhc, "hc_post_cf", count("post", post))
    monkeypatch.setattr(mhc, "hc_post_pre_norm", count("post_pre", post_pre))
    _run(eng, meta, s0, pools, False, monkeypatch)
    assert n == {"post": len(LAYERS), "post_pre": len(LAYERS)}
    n.update(post=0, post_pre=0)
    _run(eng, meta, s0, pools, True, monkeypatch, fold=True)
    assert n == {"post": 1, "post_pre": 2 * len(LAYERS) - 1}


def test_glm_flash_pattern():
    """45 layers, DSA at 3, 7, ..., 43: KKK, ten DKKK blocks, DK = 12 layer launches (was 45)."""
    dsa = set(range(3, 45, 4))
    segs = DB.segments(range(45), lambda L: L in dsa)
    assert [p for p, _ in segs] == ["KKK"] + ["DKKK"] * 10 + ["DK"]
    assert [L for _, Ls in segs for L in Ls] == list(range(45))


def test_kkk_block_has_no_context_input(fake, monkeypatch):
    """The leading K-only block takes no context bucket (one NEFF per row bucket, whatever the context)."""
    eng, meta, s0, _, pools = fake
    got = {}

    def comp(name, fn):
        def f(pat, *a):
            got.setdefault(pat, a)
            return fn(pat, *a)
        return f

    eng._compiled = comp
    _run(eng, meta, s0, pools, True, monkeypatch)
    # args after pat: streams, ws, pools, slots, start, n_valid, B, T, Cb, ...
    assert got["KKK"][4] is None and got["KKK"][8] == 0
    assert got["DKKK"][8] == 8704 and got["DK"][8] == 8704


@pytest.mark.parametrize("fold", [False, True])
def test_blocks_bitwise_per_layer_with_pad_rows_masked(fake, monkeypatch, fold):
    """i15 plan 2 composed with plan 7: with the decode validity column in the step meta (engine._decode_keep,
    PAD_ROWS_MASKED), every MoE layer's FFN inside a block gets the same keep_all tensor the per-layer regions pass
    (the dense layer 0 none), and the blocks stay bitwise the per-layer regions (streams and pools)."""
    eng, meta, s0, calls, pools = fake
    keep = (torch.arange(N) % 16 < 10).to(torch.float32).view(-1, 1)  # 10 of 16 rows valid per group
    meta = dict(meta, keep_all=keep)
    ref, (ssm0, lat0) = _run(eng, meta, s0, pools, False, monkeypatch)
    ref_calls = [c for c in calls if c[0] == "core"]
    calls.clear()
    new, (ssm1, lat1) = _run(eng, meta, s0, pools, True, monkeypatch, fold)
    assert torch.equal(new, ref)
    assert all(torch.equal(ssm0[L], ssm1[L]) for L in ssm0) and all(torch.equal(lat0[L], lat1[L]) for L in lat0)
    got = [c for c in calls if c[0] == "core"]
    assert got == ref_calls
    assert [c[4] for c in got] == [None] + [keep.data_ptr()] * (len(LAYERS) - 1)
    # the mask is live: without it the streams differ
    calls.clear()
    nomask, _ = _run(eng, dict(meta, keep_all=None), s0, pools, True, monkeypatch, fold)
    assert not torch.equal(nomask, new)
