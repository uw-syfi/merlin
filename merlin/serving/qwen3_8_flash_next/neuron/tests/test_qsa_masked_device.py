"""QSA round 9 (qsa.md) on the device: the masked prefill front / back vs the engine default, at profile-A shapes
(T 512, TP4 rank 0: 6 Q heads, 1 KV head) with random weights (seeded, no checkpoint needed).

Run (one core, under the device lock): python -m pytest flashnext/neuron/tests/test_qsa_masked_device.py -q -s
Checks per bucket C in (4096, 8192) and chunk start:
  - the front's group mask equals the default front's selection (NKI top-k ids -> `_dense_mask`), and the select
    kernel's mask equals the torch radix mask, bitwise;
  - the back's output y is within the QSA operator tolerance of the fp32 attention of that selection, and not
    materially worse than the default back (`torch_dense`);
  - the select kernel on crafted ties equals the reference's stable-sort set.
"""

from __future__ import annotations

import random

import pytest
import torch

try:
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    rt.backend()
    HAVE_DEV = True
except Exception:  # noqa: BLE001 - CPU host: no lite runtime
    HAVE_DEV = False

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_qsa_masked as TT

pytestmark = pytest.mark.skipif(not HAVE_DEV, reason="needs the Neuron device runtime")
TOL = 2e-2


def _weights(seed=0):
    g = torch.Generator().manual_seed(seed)

    def rn(*s, scale=None):
        return (torch.randn(*s, generator=g) * (scale or s[-1] ** -0.5)).to(torch.bfloat16)

    H = 2560
    full = {"q_proj": rn(24 * 512, H), "k_proj": rn(2 * 256, H), "v_proj": rn(2 * 256, H), "o_proj": rn(H, 24 * 256),
            "q_norm": rn(256, scale=0.1), "k_norm": rn(256, scale=0.1), "idx_qk": rn(4 * 128 + 128, H),
            "idx_q_ln": rn(128, scale=0.1), "idx_k_ln": rn(128, scale=0.1)}
    return Q.shard_qsa_weights(full, 0, 4)


@pytest.mark.parametrize("C,start", [(4096, 3584), (8192, 7680), (8192, 4096), (8192, 5000)])
def test_masked_prefill_device(C, start):
    dev = rt.device(0)
    T = 512
    g = torch.Generator().manual_seed(C + start)
    w = {k: v.to(dev) for k, v in _weights().items()}
    cache = Q.new_cache(1024, 1)
    for t in cache.values():
        t.copy_((torch.randn(t.shape, generator=g) * 0.5).to(t.dtype))
    cache = {k: v.to(dev) for k, v in cache.items()}
    rnd = random.Random(C + start)
    free = list(range(1, 1024))
    rnd.shuffle(free)
    nb = -(-(start + T) // 32)
    tab = [free.pop() for _ in range(nb)] + [0] * (C // 32 - nb)
    bt = torch.tensor(tab, dtype=torch.int32, device=dev)
    pos = torch.arange(start, start + T, device=dev)
    se = torch.tensor([start + T], device=dev)
    rope = Q.make_rope_table(16384).to(dev)
    x = (torch.randn(T, 2560, generator=g) * 0.5).to(torch.bfloat16).to(dev)
    fa = (x, w, cache, rope, pos, se, bt)
    q, gate, k, v, groups, valid = rt.compile(lambda *a: Q.qsa_prefill_front(*a))(*fa)
    y0 = rt.compile(lambda *a: Q.qsa_prefill_back(*a, attn_impl=Q.prefill_attn_auto(C)))(
        q, gate, k, v, groups, valid, cache, pos, bt, w["o_proj"])
    outs = {}
    for sel in ("torch", "nki"):
        outs[sel] = rt.compile(lambda *a, s=sel: Q.qsa_prefill_front_masked(*a, select_impl=s))(*fa)
    _, _, _, _, gm, aux = outs["nki"]
    y1 = rt.compile(lambda *a: Q.qsa_prefill_back_masked(*a))(q, gate, gm, aux, cache, pos, bt, w["o_proj"])
    cpu = {n: t.cpu() for n, t in dict(q=q, gate=gate, groups=groups, valid=valid, gm=gm, gmt=outs["torch"][4],
                                         y0=y0, y1=y1, pos=pos, bt=bt, o=w["o_proj"]).items()}
    NG = C // 4
    dm = Q._dense_mask(cpu["pos"][None], cpu["groups"], cpu["valid"], C)[0]
    base = dm.reshape(T, NG, 4).any(-1) & (torch.arange(NG)[None] < ((cpu["pos"] + 1) // 4)[:, None])
    assert torch.equal(cpu["gm"][0] > 0, base)
    assert torch.equal(cpu["gm"], cpu["gmt"])
    cc = {n: t.cpu() for n, t in cache.items()}
    K = Q.gather_context(cc["k"], cpu["bt"][None])[0, :, 0].float()
    V = Q.gather_context(cc["v"], cpu["bt"][None])[0, :, 0].float()
    lg = (torch.einsum("thd,sd->ths", cpu["q"].float(), K) / 16).masked_fill(~dm[:, None, :], -1e30)
    att = torch.einsum("ths,sd->thd", torch.softmax(lg, -1), V)
    y32 = (att * torch.sigmoid(cpu["gate"].float())).flatten(-2) @ cpu["o"].float().t()

    def rel(y):
        return ((y.float() - y32).norm() / y32.norm()).item()

    rowmax = ((cpu["y1"].float() - y32).norm(dim=-1) / y32.norm(dim=-1)).max().item()
    print(f"C={C} start={start}: y rel vs fp32 masked {rel(cpu['y1']):.3e} default {rel(cpu['y0']):.3e}, "
          f"row max {rowmax:.3e}")
    assert torch.isfinite(cpu["y1"].float()).all()
    assert rel(cpu["y1"]) < TOL and rowmax < TOL
    assert rel(cpu["y1"]) <= 1.2 * rel(cpu["y0"])


@pytest.mark.parametrize("C,start", [(8192, 7680), (4096, 3584)])
def test_select_kernel_ties_device(C, start):
    dev = rt.device(0)
    T = 512
    pos = torch.arange(start, start + T)[None]
    sc = TT._scores(T, C // 4, C + start)
    m = rt.compile(Q.indexer_select_mask_nki)(sc.to(dev), pos.to(dev)).cpu()
    assert torch.equal(m, TT._reference_group_mask(sc, pos, C))
    assert torch.equal(m, Q.indexer_select_mask(sc, pos))
