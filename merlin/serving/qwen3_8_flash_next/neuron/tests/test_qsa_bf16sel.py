"""Plan 34's bf16-prefilter select kernels in the NKI CPU simulator (`qsa_decode_select_nki.qsa_topk512pf`,
`qsa_sharded_front_nki.qsa_front_local512pf` (K_A'), `qsa_front_bias_pool` (K_C')):

- decode `qsa_topk512pf`: the stable-sort top-512 SET and x at its ids bit for bit, the same sets as today's
  `qsa_topk512v`, on random rows, > 256 exact ties straddling the 512th value (cut), all-negative, near-uniform (one
  bf16 key), -0.0 / denormal ties, fewer than 512 / 768 visible (-1e30), zero scores minus the tie term, huge values,
  partial tiles; its probe (fallback off) decides exactly the rows `qsa_sharded.pf_decided` names, and those exactly;
- K_A' `qsa_front_local512pf`: K_A's local top-512 set and values (test_qsa_front's crafted rows, both heads), with
  chunked (default, `PF_GATHER_W`-column chunks; also 1,024-column chunks, 4 per row) and one-shot candidate
  gathers; its probe is exact on every `pf_decided` row; its dump probe's stages match the host's
  (`qsa_sharded.pf_dump_diff`: keys, candidates, gathered values, certificate, all clean);
- K_C' `qsa_front_bias_pool`: bit for bit K_C's group bias.
The full-NEFF BIRSim checks are in test_qsa_bf16sel_birsim.py.

    python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_bf16sel.py -q
"""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_front_nki as FK  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_decode_select_nki import (  # noqa: E402
    qsa_topk512pf, qsa_topk512pf_probe, qsa_topk512v)
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_qsa_front import (  # noqa: E402
    _SIM_LOCK, _check_cand, _ka_reference, _np, _rand_rows)

S = SH.KV_SHARDS


class Sim:
    """`nki.simulate(nki.jit(kernel))[grid](*torch tensors)` -> torch tensor(s) (tuples kept, bf16 kept)."""

    def __init__(self, kernel):
        self.k = nki.simulate(nki.jit(kernel))

    def __getitem__(self, grid):
        def one(o):
            o = np.asarray(o)
            if o.dtype.name == "bfloat16":
                return torch.from_numpy(o.astype(np.float32)).to(torch.bfloat16)
            return torch.from_numpy(np.ascontiguousarray(o))

        def call(*args):
            with _SIM_LOCK:
                out = self.k[grid](*[_np(a) for a in args])
            return tuple(one(o) for o in out) if isinstance(out, (tuple, list)) else one(out)
        return call


def decode_rows(R, NG, seed):
    """[R, NG] fp32 rows of every class the self-tests use (row r % 16 picks the class)."""
    g = torch.Generator().manual_seed(seed)
    gid = torch.arange(NG).float()
    x = torch.randn(R, NG, generator=g).abs() * 3 - gid * Q._TIE_EPS        # visible masked scores
    for r in range(R):
        k = r % 16
        if k == 1:
            x[r, 300:] = Q._NEG                                                # 300 visible (< 512)
        elif k == 2:
            x[r, 700:] = Q._NEG                                                # 700 visible (512 .. 768)
        elif k == 3:
            v = torch.randn(NG, generator=g)
            v[torch.randperm(NG, generator=g)[:400]] = float(v.sort(descending=True).values[480])
            x[r] = v                                                           # 400 exact ties over the 512th
        elif k == 4:
            x[r] = -torch.rand(NG, generator=g) - 1                            # all negative
        elif k == 5:
            x[r] = 1.0 + torch.rand(NG, generator=g) * 1e-4                    # near-uniform: one bf16 key
        elif k == 6:
            x[r] = -(gid * Q._TIE_EPS)                                         # zero scores minus the tie term
        elif k == 7:
            x[r, ::3] = -0.0
            x[r, 1::3] = 0.0
        elif k == 8:
            x[r, : NG // 2] = 1e-40                                            # denormal ties
        elif k == 9:
            x[r, ::7] = 3e38
        elif k == 10:
            x[r] = torch.randn(NG // 4, generator=g).repeat(4)                 # 4-way ties, no cut
        elif k == 11:
            x[r] = torch.round(torch.randn(NG, generator=g) * 4) / 4          # few distinct values
        elif k == 12:
            x[r] = torch.randn(NG, generator=g) * 1e-3 - 2.0                   # negative, many bf16 ties
        elif k == 13:
            x[r, :] = Q._NEG
            x[r, 5:9] = 1.0                                                    # 4 visible
    return x


def _check_decode(x, idx, val):
    R = x.shape[0]
    ref = torch.sort(-x, dim=-1, stable=True).indices[:, :512]
    want = torch.gather(x, -1, idx.long())
    assert torch.equal(val.view(torch.int32), want.view(torch.int32))
    bad = [r for r in range(R) if sorted(idx[r].tolist()) != sorted(ref[r].tolist())]
    assert not bad, bad


@pytest.mark.parametrize("R,NG", [(16, 1024), (13, 4096)])
def test_topk512pf(R, NG):
    x = decode_rows(R, NG, seed=R + NG)
    idx, val = Sim(qsa_topk512pf)[2](x)
    _check_decode(x, idx, val)
    old, _ = Sim(qsa_topk512v)[2](x)
    for r in range(R):
        assert sorted(idx[r].tolist()) == sorted(old[r].tolist()), r


@pytest.mark.parametrize("R,NG", [(16, 1024), (8, 16384)])
def test_topk512pf_probe(R, NG):
    """Fallback off: the kernel's ok flags are `pf_decided`'s, and every decided row is exact."""
    x = decode_rows(R, NG, seed=3 * R + NG)
    idx, val, ok = Sim(qsa_topk512pf_probe)[2](x)
    dec = SH.pf_decided(x)[:, 0]
    assert torch.equal(ok[:, 0] > 0.5, dec), (ok[:, 0], dec)
    assert bool(dec.any()) and bool((~dec).any())
    _check_decode(x[dec], idx[dec], val[dec])


@pytest.mark.parametrize("T,NL,chunks,gw", [(64, 1024, False, None), (256, 4096, False, None), (256, 4096, True, None),
                                            (256, 4096, True, 1024)])
def test_local512pf(T, NL, chunks, gw):
    sc, pos = _rand_rows(T, NL, seed=T + NL)
    s = 3
    nvl, s8 = SH.front_aux(pos.view(1, T), torch.tensor([s]), NL)
    aux = torch.cat([nvl, s8, torch.zeros_like(nvl), torch.zeros_like(nvl)], -1)
    kw = {} if gw is None else dict(gw=gw)
    ka = Sim(lambda a, b, c: FK.qsa_front_local512pf(a, b, c, gather_chunks=chunks, **kw))
    for h in (0, 1):
        cand = ka[2](sc[0].contiguous(), aux, torch.tensor([[h * T // 2]], dtype=torch.int32))
        _check_cand(cand, *_ka_reference(sc, pos, s, h))


def test_local512pf_probe():
    T, NL, s = 256, 4096, 1
    sc, pos = _rand_rows(T, NL, seed=11)
    nvl, s8 = SH.front_aux(pos.view(1, T), torch.tensor([s]), NL)
    aux = torch.cat([nvl, s8, torch.zeros_like(nvl), torch.zeros_like(nvl)], -1)
    ka = Sim(lambda a, b, c: FK.qsa_front_local512pf(a, b, c, fallback=False))
    masked = SH._masked_values(sc, pos.view(1, T), torch.tensor([s]))
    for h in (0, 1):
        cand = ka[2](sc[0].contiguous(), aux, torch.tensor([[h * T // 2]], dtype=torch.int32))
        rows = slice(h * T // 2, (h + 1) * T // 2)
        dec = SH.pf_decided(masked[0, rows])[:, 0]
        assert bool(dec.any()) and bool((~dec).any())
        lv, lgid = _ka_reference(sc, pos, s, h)
        _check_cand(cand[:, dec], lv[:, dec], lgid[:, dec])


@pytest.mark.parametrize("kern", ["qsa_front_local512pf_dump_g1", "qsa_front_local512pf_dumpx_g1"])
def test_local512pf_dump(kern):
    """The dump probe's stages agree with the host reference (`pf_dump_diff` reports nothing wrong) on
    `pf_prefill_rows`' classes; one injected wrong key / gathered value is reported at its tile, row and stage."""
    T, NL, s = 512, 2048, 1
    sc, pos = SH.pf_prefill_rows(T, NL, seed=5)
    nvl, s8 = SH.front_aux(pos.view(1, T), torch.tensor([s]), NL)
    aux = torch.cat([nvl, s8, torch.zeros_like(nvl), torch.zeros_like(nvl)], -1)
    masked = SH._masked_values(sc, pos.view(1, T), torch.tensor([s]))[0]
    ka = Sim(getattr(FK, kern))
    for h in (0, 1):
        outs = list(ka[2](sc.contiguous(), aux, torch.tensor([[h * T // 2]], dtype=torch.int32)))
        assert len(outs) == (7 if "dumpx" in kern else 6)
        dd = SH.pf_dump_diff(masked, h, outs, shard=s)
        assert all(v == 0 for k, v in dd["total"].items() if k != "decided"), dd["total"]
        assert dd["total"]["decided"] > 0 and not dd["first"]
    kd = outs[1].clone().view(torch.int16).reshape(T // 2, NL)
    kd[130, 7] ^= 0x40                                                   # row 130 = tile 1 (rows 128 ..)
    vd = outs[4].clone()
    vd[200, 3] = vd[200, 3] + 1.0
    outs[1], outs[4] = kd.view(torch.bfloat16).reshape(outs[1].shape), vd
    dd = SH.pf_dump_diff(masked, 1, outs, shard=s)
    assert dd["per_tile"][1]["key_rows"] == 1 and dd["per_tile"][1]["gather_rows"] == 1, dd["per_tile"]
    assert [e["row"] for e in dd["first"]] == [130, 200] and dd["first"][0]["key_cols"] == [7, 7]


@pytest.mark.parametrize("T,NL", [(256, 2048), (128, 8192)])
def test_bias_pool(T, NL):
    sc, pos = _rand_rows(T, NL, seed=7 * T + NL)
    s = 2
    shard = torch.tensor([s])
    masked = SH._masked_values(sc, pos.view(1, T), shard)
    lv, _ = SH._topk_stable_vi32(masked, 512)
    thr = lv[..., 383:384].clone()
    on = thr > Q._NEG
    n = ((masked == thr) & on).sum(-1, keepdim=True).float()
    quota = torch.stack([n[0, r] * [0.0, 0.5, 1.0, 3.0][r % 4] for r in range(T)])[None].floor()
    on[0, ::9] = False
    thr[0, ::9] = Q._NEG
    og = SH.open_group_local(pos.view(1, T), shard)
    nvl, s8 = SH.front_aux(pos.view(1, T), shard, NL)
    st = torch.cat([thr[0], on[0].float(), quota[0], og[0], nvl, s8, torch.zeros_like(nvl), torch.zeros_like(nvl)],
                   -1)
    got = Sim(FK.qsa_front_bias_pool)[2](sc[0].contiguous(), st)
    want = Sim(FK.qsa_front_bias)[2](sc[0].contiguous(), st)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    assert torch.equal(got, SH.group_bias(SH._mask_from(masked, thr, on, quota), og)[0])


def test_pf_decided_keys():
    """pf_decided on hand-made rows: a clear gap (decided), one key everywhere, a denormal / zero H, a straddling tie."""
    x = torch.zeros(4, 1024)
    x[0] = torch.linspace(10, 1, 1024)
    x[1] = 1.0 + torch.arange(1024).float() * 1e-7
    x[2, :600] = 1e-40
    x[2, 600:] = -1.0
    x[3] = torch.linspace(10, 1, 1024)
    x[3, 500:520] = x[3, 510]
    assert SH.pf_decided(x)[:, 0].tolist() == [True, False, False, False]
    assert np.isfinite(x.numpy()).all()


def test_pf_self_test(monkeypatch):
    """`qsa_sharded.pf_self_test` (the bench's device check) end to end with the simulated kernels at small shapes:
    it passes on the real kernels and names a kernel that drops one selected id."""
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    dec = {"topkv": Sim(qsa_topk512v), "topkv_pf": Sim(qsa_topk512pf), "topkv_pf_probe": Sim(qsa_topk512pf_probe)}
    front = {"local": Sim(FK.qsa_front_local512), "local_pf": Sim(FK.qsa_front_local512pf),
             "bias": Sim(FK.qsa_front_bias), "bias_pool": Sim(FK.qsa_front_bias_pool)}
    monkeypatch.setattr(SH, "_DECODE_NKI", dec)
    monkeypatch.setattr(SH, "_JIT_FRONT", front)
    kw = dict(decode=((4, 1024), (16, 1024), (24, 2048)), prefill=((64, 1024),), log=lambda *_: None)
    st = SH.pf_self_test("cpu", **kw)
    assert st["decode_B16_NL1024_set0_decided"] > 0 and st["decode_B24_NL2048_set0_decided"] > 0
    assert st["prefill_mixed_T64_NL1024_h0_decided"] > 0
    front.update(local_pf_probe=Sim(FK.qsa_front_local512pf_probe), local_pf_dump=Sim(FK.qsa_front_local512pf_dump))
    st = SH.pf_self_test("cpu", decode=(), prefill=((256, 1024),), log=lambda *_: None, row_sets=("mixed", "served"),
                         front=("local_pf", "local_pf_probe", "local_pf_dump"))
    assert st["prefill_served_T256_NL1024_h1_tiles_certified"] == 2  # the served rows' tiles take the fast path
    assert st["dump_local_pf_dump_served_T256_NL1024_h0"]["total"]["out_rows"] == 0

    good = dec["topkv_pf"]

    class Bad:
        def __getitem__(self, grid):
            def call(x):
                idx, val = good[grid](x)
                idx[0, 0], val[0, 0] = idx[0, 1], val[0, 1]
                return idx, val
            return call

    monkeypatch.setitem(dec, "topkv_pf", Bad())
    with pytest.raises(RuntimeError, match="topkv_pf: B4_NL1024: decode set 0"):
        SH.pf_self_test("cpu", **kw)
