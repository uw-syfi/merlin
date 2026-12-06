"""Plan 27 (CPU): the prefill regions with the FFN block's mHC ends in the attention regions
(`engine.PREFILL_MHC_IN_ATTN`) run the same ops in the same order as plan 3's split (`r_attn_*` + `r_ffn`) and as the
one-region layers (`r_layer_*`): on CPU (eager torch, real mHC torch ops at prefill sizes, collectives and attention /
FFN partials replaced by deterministic torch stand-ins) the final streams are bitwise equal. The device's regrouped
graphs may round differently; that is the device job's question."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.glm5_flash.neuron.engine import engine as E
from merlin.serving.glm5_flash.neuron.ops import mhc, moe

D, H, N = 256, 4, 40  # hidden, hc streams, rows (> DECODE_MAX_N: the torch mHC path)


def _hc(g):
    def one():
        return {"fn": (torch.randn(24, H * D, generator=g) * 0.02).to(torch.bfloat16),
                "base": torch.randn(24, generator=g) * 0.1, "scale": torch.rand(3, generator=g) + 0.5}

    return {"attn": one(), "ffn": one(), "in_norm": (1 + 0.1 * torch.randn(D, generator=g)).to(torch.bfloat16),
            "post_norm": (1 + 0.1 * torch.randn(D, generator=g)).to(torch.bfloat16)}


@pytest.fixture
def fake(monkeypatch):
    g = torch.Generator().manual_seed(27)
    layers = list(range(6))
    dsa = {3}
    w = {L: {"hc": _hc(g), "attn": {"wa": torch.randn(D, D, generator=g) * 0.05},
             "ffn": {"wf": torch.randn(D, D, generator=g) * 0.05}} for L in layers}
    calls = []

    def attn_kda(streams, w_, conv, ssm, slot, start, nv, mix, eps):
        hn, cf = mhc.hc_pre_norm(streams, w_["hc"]["attn"], w_["hc"]["in_norm"], eps, mix_dtype=mix)
        calls.append("kda")
        return hn.float() @ w_["attn"]["wa"], cf  # fp32 "RS(tp) sum"

    def attn_dsa(streams, w_, lat, ik, ig, pk, slots, start, nv, B, T, Cb, mix, eps, own_rows=None):
        hn, cf = mhc.hc_pre_norm(streams, w_["hc"]["attn"], w_["hc"]["in_norm"], eps, mix_dtype=mix)
        calls.append("dsa")
        return torch.tanh(hn.float() @ w_["attn"]["wa"]), cf

    def core(hn, w_, impl, own_route=False, keep_own=None, keep_all=None):  # i15 plan 2: + the rows' validity
        calls.append(("core", own_route))
        return torch.sin(hn.float() @ w_["ffn"]["wf"])  # fp32 "RS(world) sum"

    monkeypatch.setattr(E, "_attn_kda_prefill", attn_kda)
    monkeypatch.setattr(E, "_attn_dsa", attn_dsa)
    monkeypatch.setattr(E, "_ffn_core", core)
    eng = object.__new__(E.Engine)
    eng.ecfg = SimpleNamespace(mix_dtype="bf16", ffn_impl="auto")
    eng.cfg = SimpleNamespace(rms_norm_eps=1e-5, is_dsa=lambda L: L in dsa)
    eng.layers, eng.w = layers, w
    eng.conv = eng.ssm = {L: None for L in layers}
    eng.lat = eng.ik = eng.ig = eng.pk = {L: None for L in layers}
    eng._fn = {}
    eng._compiled = lambda name, fn: fn  # eager
    eng._throttle = lambda pend, out: pend.append(out)
    meta = {k: None for k in ("slots", "start", "n_valid", "slot0", "start0", "n0")}
    meta.update(B=1, T=N, C=N)
    s0 = (torch.randn(N, H, D, generator=g)).to(torch.bfloat16)
    return eng, meta, s0, calls


def _run(eng, meta, s0, split, mhc_in_attn, monkeypatch):
    monkeypatch.setattr(E, "PREFILL_SPLIT", split)
    monkeypatch.setattr(E, "PREFILL_MHC_IN_ATTN", mhc_in_attn)
    return eng._layers(s0, "prefill", meta, deque())


def test_regrouped_bitwise_plan3_split_and_one_region(fake, monkeypatch):
    eng, meta, s0, calls = fake
    # the one-region layers (r_layer_*: they call E._ffn, which calls the patched E._ffn_core)
    one = _run(eng, meta, s0, False, False, monkeypatch)
    split = _run(eng, meta, s0, True, False, monkeypatch)
    calls.clear()
    new = _run(eng, meta, s0, True, True, monkeypatch)
    assert torch.equal(split, one)
    assert torch.equal(new, split)
    assert new.dtype == torch.bfloat16 and new.shape == s0.shape
    # one attention + one mHC-free core per layer, owner routing passed through
    assert calls == [c for L in eng.layers for c in (("dsa" if L == 3 else "kda"), ("core", E.PREFILL_OWNER_ROUTING))]


def test_region_kinds(fake, monkeypatch):
    eng, meta, s0, _ = fake
    seen = []
    orig = eng._compiled
    eng._compiled = lambda name, fn: (seen.append(name), orig(name, fn))[1]
    _run(eng, meta, s0, True, True, monkeypatch)
    assert seen == ["kda_prefill_attn_mhc", "ffn_core", "kda_prefill_attn_mhc2", "ffn_core", "kda_prefill_attn_mhc2",
                    "ffn_core", "dsa_attn_mhc2", "ffn_core", "kda_prefill_attn_mhc2", "ffn_core",
                    "kda_prefill_attn_mhc2", "ffn_core", "hc_post"]


def test_decode_unchanged(fake, monkeypatch):
    """Decode never takes the regrouped path (the flag is prefill only)."""
    eng, meta, s0, _ = fake
    monkeypatch.setattr(E, "PREFILL_MHC_IN_ATTN", True)
    monkeypatch.setattr(E, "DECODE_BLOCKS", False)  # plan 7's decode blocks: tests/test_plan7_decode_blocks.py
    hit = []
    monkeypatch.setattr(E.Engine, "_layers_mhc_in_attn", lambda *a: hit.append(1))
    monkeypatch.setattr(E, "r_layer_kda_decode", lambda s, *a: s)
    monkeypatch.setattr(E, "r_layer_dsa", lambda s, *a: s)
    eng._layers(s0, "decode", meta, deque())
    assert not hit


def test_ffn_core_is_ffn_without_mhc(monkeypatch):
    """`_ffn` == hc_post_cf(_ffn_core(hn)) after hc_post_pre_norm (the refactor keeps the parent's graph)."""
    seen = {}
    monkeypatch.setattr(E, "_ag", lambda x, scope: x)
    monkeypatch.setattr(E, "_rs", lambda x, scope: x)
    monkeypatch.setattr(moe, "ffn_auto", lambda rows, w: (seen.setdefault("rows", rows), rows.float() * 2)[1])
    g = torch.Generator().manual_seed(3)
    w = {"hc": _hc(g), "ffn": {"sh_gu": None}}
    s = torch.randn(N, H, D, generator=g).to(torch.bfloat16)
    y = torch.randn(N, D, generator=g)
    _, cf = mhc.hc_pre_norm(s, w["hc"]["attn"], w["hc"]["in_norm"], 1e-5, mix_dtype="bf16")
    a = E._ffn(s, y, cf, w, "bf16", 1e-5, "auto")
    s2, hn, cf2 = E._ffn_pre(s, y, cf, w, "bf16", 1e-5)
    b = E.r_hc_post(E.r_ffn_core(hn, w, "auto"), s2, cf2)
    assert torch.equal(a, b)
