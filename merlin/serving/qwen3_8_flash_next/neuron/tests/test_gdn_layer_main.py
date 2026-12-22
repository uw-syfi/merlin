"""gdn_g1_variant "g1_main": origin/main's G1 kernel for main's profiles (PD_DECODE_8C). ops/gdn_layer_main_nki.py is
origin/main 51d52440's ops/gdn_layer_nki.py byte for byte (kernel name gdn_core_tkg); decode_pd.g1_gdn runs it through
main's call (one launch, no B03 tags, no chunks) and the start-up self-test (gdn_layer.core_self_test) checks it at
main's batch. The campaign's "g1" (gdn_layer_nki.py) stays the 200M pools' G1.

    python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_gdn_layer_main.py -q
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer as GL

OPS = Path(GL.__file__).parent
MAIN_SHA256 = "56f859addab5417d8fa703f0ac569aab150e673fd6e7a4dd0b04df4f22ca9c83"  # origin/main 51d52440's gdn_layer_nki.py


def test_main_copy_is_mains_bytes_and_imports_only_nki():
    src = (OPS / "gdn_layer_main_nki.py").read_bytes()
    assert hashlib.sha256(src).hexdigest() == MAIN_SHA256
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add("." * node.level + (node.module or ""))
    assert mods == {"nki.isa", "nki.language", "nkilib.core.utils.kernel_assert"}, mods


def test_main_copy_names_and_layout():
    pytest.importorskip("nki")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer_main_nki as KM
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer_nki as K

    assert KM.kernel_name("g1") == KM.CORE_KERNELS["g1"].__name__ == "gdn_core_tkg"
    assert GL.ssm_layout(GL.G1_MAIN) == KM.CORE_VARIANTS["g1"][1] == "hkv"
    assert KM.CORE_KERNELS["g1"] is not K.CORE_KERNELS["g1"]  # the campaign's "g1": the same name, its own body


def _main_g1_gdn(x, w, win, ssm, pend, sl, crd, cwr, sel, L: int, core):
    """origin/main 51d52440's decode_pd.g1_gdn (the reference call)."""
    N, H = x.shape
    Bp = sl.shape[-1]
    S = win.shape[0]
    xp = x if Bp * L == N else torch.cat([x, x.new_zeros(Bp * L - N, H)], 0)
    y = core(xp, w, win.view(S * win.shape[1], win.shape[2]), ssm.view(S, -1), pend, sl, crd, cwr, sel)
    return y[:N]


@pytest.mark.parametrize("B,Bp,L", [(7, 8, 3), (8, 8, 3), (22, 24, 4)])
def test_g1_gdn_main_is_mains_call(monkeypatch, B, Bp, L):
    """variant "g1_main": main's call exactly (the same operands, one launch even where the campaign's "g1" chunks,
    no tag or variant reaching the kernel); the campaign's "g1" at B 24 L 4 runs two tagged launches."""
    H, S, C = 16, Bp + 2, 8
    g = torch.Generator().manual_seed(7)
    x = torch.randn(B * L, H, generator=g)
    win = torch.randn(S, 3 + L, C, generator=g)
    ssm = torch.randn(S, 2, 4, generator=g)
    pend = torch.randn(S, 5, generator=g)
    sl, crd, cwr = (torch.arange(Bp, dtype=torch.int32).view(1, Bp) + i for i in range(3))
    sel = torch.zeros(1, Bp * (L + 1))
    w = {"g1_wi": torch.ones(1)}

    def recorder(calls):
        def core(*args, **kw):
            calls.append((args, kw))
            return args[0] * 2.0 + 1.0
        return core

    main_calls, got_calls = [], []
    want = _main_g1_gdn(x, w, win, ssm, pend, sl, crd, cwr, sel, L, recorder(main_calls))
    monkeypatch.setattr(GL, "gdn_core_main", recorder(got_calls))
    got = DP.g1_gdn(x, w, win, ssm, pend, sl, crd, cwr, sel, L, tag="g0", variant=GL.G1_MAIN)
    assert torch.equal(got, want)
    assert len(got_calls) == len(main_calls) == 1
    (ga, gk), (ma, mk) = got_calls[0], main_calls[0]
    assert gk == mk == {} and len(ga) == len(ma) == 9
    for a, b in zip(ga, ma):
        assert (a is b) if isinstance(a, dict) else (a.shape == b.shape and torch.equal(a, b))

    if Bp * L > 64:  # the campaign's "g1": chunked (12 + 12 at B 24 L 4), tags g0 / g0b
        seen = []
        monkeypatch.setattr(GL, "gdn_core", lambda *a, variant="g1", tag="", **k: seen.append(tag) or a[0])
        DP.g1_gdn(x, w, win, ssm, pend, sl, crd, cwr, sel, L, tag="g0", variant="g1")
        assert seen == ["g0", "g0b"]


def test_g1_self_test_main_runs_mains_batch(monkeypatch):
    """The start-up self-test of "g1_main" runs at main's batch (g1_batch(B), no chunk cap) on main's kernel."""
    seen = {}
    monkeypatch.setattr(DP, "g1_host_weights", lambda w, dims: w)
    monkeypatch.setattr(GL, "core_self_test", lambda *a, **k: seen.update(k) or {"ok": True})
    DP.g1_self_test({}, None, "cpu", B=10, L=3, conv_dtype=torch.float32, variant=GL.G1_MAIN)
    assert seen["B"] == DP.g1_batch(10) == 12 and seen["variant"] == GL.G1_MAIN and seen["L"] == 3


def test_core_self_test_g1_main_sim(monkeypatch):
    """Main's kernel through the NKI CPU simulator in the start-up self-test (chained steps vs the torch decode path,
    a padded row, a reused slot) at the TP4 rank shape, B 8 L 3: what PD_DECODE_8C runs at start-up."""
    pytest.importorskip("nki")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer_main_nki as KM
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_gdn_layer_nki as TG

    monkeypatch.setitem(GL._K, GL.G1_MAIN, TG.SimCore(KM.CORE_KERNELS["g1"]))
    dims = G.gdn_dims(tp=TG.TP)
    w = G.shard_gdn_weights(TG.synth_weights(), 1, TG.TP)
    r = GL.core_self_test(w, dims, "cpu", B=8, L=3, steps=3, run=TG.eager, variant=GL.G1_MAIN)
    assert r["kernel"] == "gdn_core_tkg"
    assert max(r["rel_y"]) < GL.TOL_Y and max(r["rel_fold"]) < GL.TOL_FOLD and all(r["window_exact"])
    assert max(r["rel_ssm"]) < GL.TOL_SSM and r["rel_ssm_last"] < GL.TOL_SSM
