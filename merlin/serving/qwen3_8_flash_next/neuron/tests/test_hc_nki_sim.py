"""The fused HC kernels in the NKI CPU simulator vs the fp32 reference and the torch impl: hc_mix "nki_fused" (main's
`hc_main_nki` on the "v2" weight layout) and "nki_fused_v3" (`hc_nki`'s v3_st on the "v3" layout).

Host-only (no device): ~/merlin-src/venv/bin/python -m pytest flashnext/neuron/tests/test_hc_nki_sim.py -q
Random weights / activations at the real shapes (H=2560, HC=4, R=320). Covers decode and prefill row counts (one
row tile, and a partial second row tile), LNC1 and LNC2, the combine+mix kernel and the final mixer (no inject).
Tolerance: BF16, rel err < 2e-2, and not worse than torch + 1e-3.
"""

from __future__ import annotations

import os

import pytest
import torch

np = pytest.importorskip("numpy")
ml_dtypes = pytest.importorskip("ml_dtypes")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
nki = pytest.importorskip("nki")

from merlin.serving.qwen3_8_flash_next.neuron.ops import hc_main_nki, hc_nki  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import hyperconnection as hcn  # noqa: E402
from merlin.serving.qwen3_8_flash_next.reference.ops import hyperconnection as ref  # noqa: E402

TOL = 2e-2
D, H, R = 10240, 2560, 320
KERNELS = pytest.mark.parametrize("K,layout", [(hc_main_nki, "v2"), (hc_nki, "v3")], ids=["nki_fused", "nki_fused_v3"])


def _bf(t):
    return t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)


def _f32(a):
    return torch.from_numpy(np.asarray(a, dtype=np.float32))


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def _weights(final, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = {"norm": torch.randn(D, generator=g) * 0.1, "down": torch.randn(R, D, generator=g) * 0.02,
         "up": torch.randn(D, R, generator=g) * 0.02,
         "inject": None if final else torch.randn(4, D, generator=g) * 0.02}
    wb = {k: (v.bfloat16() if v is not None else None) for k, v in w.items()}
    w32 = {k: (v.float() if v is not None else None) for k, v in wb.items()}
    return wb, w32, g


# 1 / 16 / 32 / 64: the 2-chip replica's decode rows per rank (B 1, B 16 x L 1 / 2 / 4)
@pytest.mark.parametrize("N,P,final", [(2, 2, False), (33, 2, False), (130, 2, False), (7, 1, False), (2, 2, True),
                                       (1, 2, False), (1, 2, True), (16, 2, False), (32, 2, False), (64, 2, False),
                                       (64, 2, True)])
@KERNELS
def test_hc_mix_sim(N, P, final, K, layout):
    wb, w32, g = _weights(final)
    wd = hcn.prep_nki(hcn.shard_hc_weights(wb), P, layout=layout)
    x = (torch.randn(N, D, generator=g) * 0.5).bfloat16()
    o = nki.simulate(nki.jit(K.hc_mix_kernel))[P](_bf(x), _bf(wd["nki_wd"]), _bf(wd["nki_up"]), wd["nki_w1"].numpy())
    mixed, inj = (_f32(o), None) if final else (_f32(o[0]), _f32(o[1]))
    em, ei = ref.hc_mix(x.float(), w32["norm"], w32["down"], w32["up"], w32["inject"], 1e-6, 4)
    bm, bi = hcn.call_mix(hcn.hc_mix_torch, x, hcn.shard_hc_weights(wb))
    assert _rel(mixed, em) < min(TOL, _rel(bm, em) + 1e-3)
    if not final:
        assert _rel(inj, ei) < min(TOL, _rel(bi, ei) + 1e-3)


@pytest.mark.parametrize("N", [1, 2, 16, 64, 130])
@KERNELS
def test_hc_combine_mix_sim(N, K, layout):
    wb, w32, g = _weights(False, seed=1)
    wd = hcn.prep_nki(hcn.shard_hc_weights(wb), 2, layout=layout)
    s = (torch.randn(N, D, generator=g) * 0.5).bfloat16()
    y = (torch.randn(N, H, generator=g) * 0.5).bfloat16()
    ij = torch.randn(N, 4, generator=g).bfloat16()
    o = nki.simulate(nki.jit(K.hc_combine_mix_kernel))[2](_bf(s), _bf(y), _bf(ij), _bf(wd["nki_wd"]),
                                                          _bf(wd["nki_up"]), wd["nki_w1"].numpy())
    new, mixed, inj = (_f32(a) for a in o)
    torch_new = hcn.hc_combine_torch(s, y, ij)
    ref_new = ref.hc_combine(s.float(), y.float(), ij.float(), 4)
    # one fused multiply-add per element (fp32 internally, one bf16 rounding): not bitwise the torch combine
    assert _rel(new, ref_new) <= _rel(torch_new, ref_new) + 1e-4
    em, ei = ref.hc_mix(torch_new.float(), w32["norm"], w32["down"], w32["up"], w32["inject"], 1e-6, 4)
    bm, bi = hcn.call_mix(hcn.hc_mix_torch, torch_new, hcn.shard_hc_weights(wb))
    assert _rel(mixed, em) < min(TOL, _rel(bm, em) + 1e-3)
    assert _rel(inj, ei) < min(TOL, _rel(bi, ei) + 1e-3)


@pytest.mark.parametrize("layout", ["v2", "v3"])
def test_prep_nki_rejects_unsupported_shapes(layout):
    wb, _, _ = _weights(False)
    bad = dict(wb, up=wb["up"][:, :256].contiguous())  # lora rank 256: the kernel is built for 320
    with pytest.raises(ValueError):
        hcn.prep_nki(hcn.shard_hc_weights(bad), 2, layout=layout)
