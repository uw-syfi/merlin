"""The union pad-row mask's two forms (`qsa_union_pd.pad_rows_unselected`, `PAD_MASK_FORM`): "wt" (served: the
per-row flag from positions viewed [W, Tw] against seq_end [W, 1]) and "rows" (each row's seq_end gathered by its
window index, [T] against [T]). Same flags, same masked_fill, so the masked bias is bit for bit the same; only the
neuronx-cc layout differs (W 4: "wt" on 4 SBUF partitions, j299's 6 ms per chunk back region). CPU only.

- rows = wt bit for bit (int16 views: -0.0 kept) for W 1 / 2 / 4, a full window, tails, an all-pad window, seq_end past
  the window, int32 seq_end with int64 positions, positions [T] or [1, T];
- the module default is "wt" and FLASHNEXT_PAD_MASK_FORM picks the form at import (an unknown value raises);
- `pad_mask_self_test` passes on CPU, and fails naming the form when a form is planted wrong;
- the chunk back's entry points forward pad_form to the mask (the split halves and the one-pass kernel set).
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_chunk_pd as CK
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP


def _bits(t):
    return t.contiguous().view(torch.int16)


def _case(T, W, n, seed=5, NL=96, start0=11, step=777):
    g = torch.Generator().manual_seed(seed)
    r = torch.rand(T, NL, generator=g)
    gb = torch.where(r < 0.3, torch.zeros(()), torch.full((), SH.GROUP_BIAS))
    gb = torch.where(r < 0.1, torch.full((), -0.0), gb).to(torch.bfloat16)
    Tw = T // W
    starts = [start0 + step * w for w in range(W)]
    pos = torch.cat([torch.arange(s, s + Tw, dtype=torch.int64) for s in starts])
    seq = torch.tensor([s + k for s, k in zip(starts, n)], dtype=torch.int64)
    return gb, pos, seq


@pytest.mark.parametrize("T,W,n", [(40, 1, [31]), (40, 1, [0]), (40, 1, [40]), (80, 2, [40, 7]),
                                   (160, 4, [40, 31, 7, 0]), (2048, 4, [512, 416, 0, 512]), (2048, 4, [600, 1, 2, 3])])
def test_rows_form_equals_wt_bit_for_bit(T, W, n):
    gb, pos, seq = _case(T, W, n)
    want = UP.pad_rows_unselected(gb, pos, seq, form="wt")
    for p in (pos, pos.view(1, T)):
        for s in (seq, seq.to(torch.int32)):
            got = UP.pad_rows_unselected(gb, p, s, form="rows")
            assert torch.equal(_bits(got), _bits(want))
    Tw = T // W
    pad = torch.cat([torch.arange(Tw) >= min(k, Tw) for k in n])
    assert bool((want[pad] == SH.GROUP_BIAS).all())                     # pad rows: the whole row unselected
    assert torch.equal(_bits(want[~pad]), _bits(gb[~pad]))              # real rows: copied bit for bit (-0.0 too)


def test_form_default_and_env():
    assert UP.PAD_MASK_FORMS == ("wt", "rows")
    if os.environ.get(UP.PAD_MASK_FORM_ENV) is None:
        assert UP.PAD_MASK_FORM == "wt"                                 # today's form until a device pass
    code = "from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP; print(UP.PAD_MASK_FORM)"
    for val in ("rows", "wt"):
        env = dict(os.environ, **{UP.PAD_MASK_FORM_ENV: val})
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        assert out.stdout.strip().splitlines()[-1] == val
    env = dict(os.environ, **{UP.PAD_MASK_FORM_ENV: "bogus"})
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "FLASHNEXT_PAD_MASK_FORM" in r.stderr


def test_default_form_follows_the_module_flag(monkeypatch):
    gb, pos, seq = _case(160, 4, [40, 31, 7, 0])
    seen = []
    real_index_select = torch.Tensor.index_select

    def spy(self, *a, **k):
        seen.append(1)
        return real_index_select(self, *a, **k)
    monkeypatch.setattr(torch.Tensor, "index_select", spy)
    for form, gathers in (("wt", False), ("rows", True)):
        seen.clear()
        monkeypatch.setattr(UP, "PAD_MASK_FORM", form)
        out = UP.pad_rows_unselected(gb, pos, seq)
        assert bool(seen) == gathers, form
        assert torch.equal(_bits(out), _bits(UP.pad_rows_unselected(gb, pos, seq, form="wt")))


@pytest.mark.parametrize("T,W,NL", [(160, 4, 64), (2048, 4, 512), (40, 1, 64)])
def test_pad_mask_self_test_passes_on_cpu(T, W, NL):
    st = UP.pad_mask_self_test("cpu", T, W, NL, log=lambda *a: None)
    assert st == {"wt": "bitwise", "rows": "bitwise"}


def test_pad_mask_self_test_catches_a_wrong_form(monkeypatch):
    real = UP.pad_rows_unselected

    def broken(gb, positions, seq_end, form=None):  # "rows" off by one window: masks window w with w + 1's end
        if form == "rows":
            seq_end = torch.roll(seq_end.reshape(-1), -1)
        return real(gb, positions, seq_end, form=form)
    monkeypatch.setattr(UP, "pad_rows_unselected", broken)
    with pytest.raises(RuntimeError, match=r"pad mask self-test failed \(form 'rows'"):
        UP.pad_mask_self_test("cpu", 160, 4, 64, log=lambda *a: None)


def test_chunk_back_forwards_pad_form(monkeypatch):
    """`prefill_back_chunk_h0` / `_h1` (`_chunk_pad_mask`) and the one-pass `union_kernel_outputs_chunk` pass their
    pad_form to the mask; None leaves it to PAD_MASK_FORM."""
    forms = []
    real = UP.pad_rows_unselected

    def spy(gb, positions, seq_end, form=None):
        forms.append(form)
        return real(gb, positions, seq_end, form=form)
    monkeypatch.setattr(UP, "pad_rows_unselected", spy)
    gb, pos, seq = _case(160, 4, [40, 31, 7, 0])
    for f in ("rows", "wt", None):
        forms.clear()
        out = CK._chunk_pad_mask(gb, pos, seq, 4, f)
        assert forms == [f] and torch.equal(_bits(out), _bits(real(gb, pos, seq, form="wt")))
    assert CK._chunk_pad_mask(gb, pos, None, 4, "rows") is gb

    class Stop(Exception):
        pass

    def glue(q12, lbt, positions, gb_, shard, W, shards=None):
        return gb_, lbt, q12, None

    def prep(g, lb):  # the one-pass kernel set: stop at the prep with the masked bias
        raise Stop(g)
    monkeypatch.setattr(CK, "chunk_glue", glue)
    for f in ("rows", None):
        forms.clear()
        with pytest.raises(Stop) as e:
            CK.union_kernel_outputs_chunk(None, None, None, None, pos, gb, None, 4, 2, kt=1024,
                                          kernels={"qsa_union_prep_pd": prep}, seq_end=seq, pad_form=f)
        assert forms == [f] and torch.equal(_bits(e.value.args[0]), _bits(real(gb, pos, seq, form="wt")))
    for name in ("chunk_back_attn", "prefill_back_chunk", "prefill_back_chunk_h0", "chunk_h1_attn",
                 "prefill_back_chunk_h1"):
        import inspect
        assert "pad_form" in inspect.signature(getattr(CK, name)).parameters, name
