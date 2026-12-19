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




def _main_g1_gdn(x, w, win, ssm, pend, sl, crd, cwr, sel, L: int, core):
    """origin/main 51d52440's decode_pd.g1_gdn (the reference call)."""
    N, H = x.shape
    Bp = sl.shape[-1]
    S = win.shape[0]
    xp = x if Bp * L == N else torch.cat([x, x.new_zeros(Bp * L - N, H)], 0)
    y = core(xp, w, win.view(S * win.shape[1], win.shape[2]), ssm.view(S, -1), pend, sl, crd, cwr, sel)
    return y[:N]




def test_g1_self_test_main_runs_mains_batch(monkeypatch):
    """The start-up self-test of "g1_main" runs at main's batch (g1_batch(B), no chunk cap) on main's kernel."""
    seen = {}
    monkeypatch.setattr(DP, "g1_host_weights", lambda w, dims: w)
    monkeypatch.setattr(GL, "core_self_test", lambda *a, **k: seen.update(k) or {"ok": True})
    DP.g1_self_test({}, None, "cpu", B=10, L=3, conv_dtype=torch.float32, variant=GL.G1_MAIN)
    assert seen["B"] == DP.g1_batch(10) == 12 and seen["variant"] == GL.G1_MAIN and seen["L"] == 3


