"""Plan 34's select kernels compiled by neuronx-cc to trn2 LNC2 NEFFs at the engine's shapes and run in BIRSim (CPU),
against the CPU references (no device):

- decode `qsa_topk512pf` at B = 4 / 16 rows x NG = 16,384 (AGENTX_2CHIP, C = 262,144) and 24 rows x NG = 32,768
  (the 16-chip layout: TP4, kv_shards 2, 262k bucket): the stable-sort set and the values bit for bit on every row
  class of test_qsa_bf16sel (fallback tiles and fast tiles in one launch); its probe's ok flags are `pf_decided`'s and
  its decided rows exact; today's `qsa_topk512v` at 24 x 32,768 (three id digits in `_values` past 16,384);
- K_A' `qsa_front_local512pf` (`PF_GATHER_W`-column gather chunks, 2,048 since plan 56: 2 / 8 / 16 per row) at
  (T, NL) = (512, 4,096), (1,024, 16,384) and (2,048, 32,768):
  K_A's set and values, both heads; its dump probe at (2,048, 16,384): every stage matches the host
  (`qsa_sharded.pf_dump_diff` clean);
- K_C' `qsa_front_bias_pool` at (512, 4,096) and (2,048, 32,768): the CPU group bias bit for bit;
- each NEFF's BIR: no PSUM tile used in two blocks (NCC_IBIR092) and no Scalar-engine instruction outside activation,
  float copies and DMA work (NCC_IINAR001).

    python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_bf16sel_birsim.py -q
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess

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
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_qsa_bf16sel import _check_decode, decode_rows  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_qsa_front import (  # noqa: E402
    _check_cand, _ka_reference, _rand_rows)

NPROG = 2


def _standalone(fn, tmp_path, monkeypatch):
    try:
        from nki.framework.compiled import StandaloneKernel
    except ImportError:
        pytest.skip("no nki StandaloneKernel (BIRSim)")
    if shutil.which("neuronx-cc") is None:
        pytest.skip("neuronx-cc not installed")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.chdir(tmp_path)  # neuronx-cc writes its log into the working directory
    return nki.jit(fn)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=True,
                                    artifacts_dir=str(tmp_path))


def _bir_problems(colz):
    """PSUM tiles used in more than one block; Scalar-engine instructions outside activation, float copies and DMA work
    (plan 31's checker, test_moe_decode_v3 639818e)."""
    if shutil.which("zstd") is None:
        pytest.skip("zstd not installed")
    b = colz.read_bytes()
    pos, frames = 8, []
    while pos < len(b):
        _, csize = struct.unpack("<II", b[pos:pos + 8])
        frames.append(b[pos + 8:pos + 8 + csize])
        pos += 8 + csize
    secs = {i: subprocess.run(["zstd", "-d", "-c"], input=frames[i], capture_output=True, check=True).stdout
            for i in (0, 1, 8)}
    fn = json.loads(secs[0])["functions"][0]
    blocks = [x["name"] for x in fn["blocks"]]
    counts = struct.unpack(f"<{len(secs[1]) // 4}I", secs[1])
    names = [blocks[i % len(blocks)] for i, c in enumerate(counts) for _ in range(c)]
    psum = {ml["name"] for a in fn["allocations"] for ml in a.get("memorylocations", []) if ml["type"] == "PSUM"}
    blob, dec, i, k, where, act = secs[8].decode(), json.JSONDecoder(), 0, 0, {}, set()
    floats = {"bfloat16", "float32", "float16"}
    while i < len(blob):
        while i < len(blob) and blob[i] in " \n\r\t,\x00":
            i += 1
        if i >= len(blob):
            break
        ins, i = dec.raw_decode(blob, i)
        ops = ins.get("ins", []) + ins.get("outs", [])
        for o in ops:
            if o.get("memref") in psum:
                where.setdefault(o["memref"], set()).add(names[k])
        dts = {o["dtype"] for o in ops if o.get("dtype")}
        if ins.get("engine") == "Activation" and not (
                ins["opcode"] in ("Activation", "DMACopy") or (ins["opcode"] == "TensorCopy" and dts <= floats)):
            act.add((ins["opcode"], tuple(sorted(dts)), ins.get("debug", {}).get("lineno")))
        k += 1
    return dict(psum_multi_block={m: sorted(v)[:4] for m, v in where.items() if len(v) > 1},
                scalar_engine=sorted(act))


def _check_bir(tmp_path):
    colz = sorted(tmp_path.rglob("*.colz"))
    assert colz, list(tmp_path.iterdir())
    for c in colz:
        bad = _bir_problems(c)
        assert not any(bad.values()), (c.name, bad)


def _t(a):
    return torch.from_numpy(np.ascontiguousarray(np.asarray(a)))


@pytest.mark.parametrize("R,NG", [(16, 16384), (4, 16384), (24, 32768)])
def test_topk512pf_birsim(R, NG, tmp_path, monkeypatch):
    x = decode_rows(R, NG, seed=R)
    k = _standalone(qsa_topk512pf, tmp_path, monkeypatch)
    idx, val = (_t(a) for a in k[NPROG](x.numpy()))
    _check_decode(x, idx, val)
    _check_bir(tmp_path)


def test_topk512v_32k_birsim(tmp_path, monkeypatch):
    R, NG = 24, 32768
    x = decode_rows(R, NG, seed=3)
    k = _standalone(qsa_topk512v, tmp_path, monkeypatch)
    idx, val = (_t(a) for a in k[NPROG](x.numpy()))
    _check_decode(x, idx, val)


@pytest.mark.parametrize("R,NG", [(16, 16384), (24, 32768)])
def test_topk512pf_probe_birsim(R, NG, tmp_path, monkeypatch):
    x = decode_rows(R, NG, seed=5)
    k = _standalone(qsa_topk512pf_probe, tmp_path, monkeypatch)
    idx, val, ok = (_t(a) for a in k[NPROG](x.numpy()))
    dec = SH.pf_decided(x)[:, 0]
    assert torch.equal(ok[:, 0] > 0.5, dec), (ok[:, 0], dec)
    _check_decode(x[dec], idx[dec], val[dec])


def _ka_inputs(T, NL, s, seed):
    sc, pos = _rand_rows(T, NL, seed=seed)
    nvl, s8 = SH.front_aux(pos.view(1, T), torch.tensor([s]), NL)
    aux = torch.cat([nvl, s8, torch.zeros_like(nvl), torch.zeros_like(nvl)], -1)
    return sc, pos, aux


@pytest.mark.parametrize("T,NL", [(512, 4096), (1024, 16384), (2048, 32768)])
def test_local512pf_birsim(T, NL, tmp_path, monkeypatch):
    s = 3
    sc, pos, aux = _ka_inputs(T, NL, s, seed=T + NL)
    k = _standalone(FK.qsa_front_local512pf, tmp_path, monkeypatch)
    for h in (0, 1):
        cand = _t(k[NPROG](sc[0].contiguous().numpy(), aux.numpy(), np.array([[h * T // 2]], np.int32)))
        _check_cand(cand, *_ka_reference(sc, pos, s, h))
    _check_bir(tmp_path)


def test_local512pf_probe_birsim(tmp_path, monkeypatch):
    """K_A' without the fallback at (2,048, 32,768): every row `pf_decided` names is exact (the fast path)."""
    T, NL, s = 2048, 32768, 1
    sc, pos, aux = _ka_inputs(T, NL, s, seed=17)
    masked = SH._masked_values(sc, pos.view(1, T), torch.tensor([s]))
    k = _standalone(FK.qsa_front_local512pf_probe, tmp_path, monkeypatch)
    for h in (0, 1):
        cand = _t(k[NPROG](sc[0].contiguous().numpy(), aux.numpy(), np.array([[h * T // 2]], np.int32)))
        dec = SH.pf_decided(masked[0, h * T // 2:(h + 1) * T // 2])[:, 0]
        assert bool(dec.any())
        lv, lgid = _ka_reference(sc, pos, s, h)
        _check_cand(cand[:, dec], lv[:, dec], lgid[:, dec])


def test_local512pf_dump_birsim(tmp_path, monkeypatch):
    """The one-shot dump probe (j164's failing device form) at (2,048, 16,384) on `pf_prefill_rows`' classes: BIRSim
    gives every stage exactly (keys, key scratch, candidates, gathered values, x after the gather, certificate)."""
    T, NL, s = 2048, 16384, 1
    sc, pos = SH.pf_prefill_rows(T, NL, seed=T + NL)
    nvl, s8 = SH.front_aux(pos.view(1, T), torch.tensor([s]), NL)
    aux = torch.cat([nvl, s8, torch.zeros_like(nvl), torch.zeros_like(nvl)], -1)
    masked = SH._masked_values(sc[None], pos.view(1, T), torch.tensor([s]))[0]
    k = _standalone(FK.qsa_front_local512pf_dumpx_g1, tmp_path, monkeypatch)

    def tt(o):
        o = np.asarray(o)
        if o.dtype.name == "bfloat16":
            return torch.from_numpy(o.view(np.int16).copy()).view(torch.bfloat16)
        return _t(o)

    outs = [tt(o) for o in k[NPROG](sc.contiguous().numpy(), aux.numpy(), np.array([[T // 2]], np.int32))]
    dd = SH.pf_dump_diff(masked, 1, outs, shard=s)
    assert dd["total"]["decided"] > 0 and not dd["first"], dd["first"]
    assert all(v == 0 for key, v in dd["total"].items() if key != "decided"), dd["total"]


@pytest.mark.parametrize("T,NL", [(512, 4096), (2048, 32768)])
def test_bias_pool_birsim(T, NL, tmp_path, monkeypatch):
    s = 2
    sc, pos = _rand_rows(T, NL, seed=9)
    shard = torch.tensor([s])
    masked = SH._masked_values(sc, pos.view(1, T), shard)
    lv, _ = SH._topk_stable_vi32(masked, 512)
    thr = lv[..., 383:384].clone()
    on = thr > Q._NEG
    n = ((masked == thr) & on).sum(-1, keepdim=True).float()
    quota = torch.stack([n[0, r] * [0.0, 0.5, 1.0, 3.0][r % 4] for r in range(T)])[None].floor()
    og = SH.open_group_local(pos.view(1, T), shard)
    nvl, s8 = SH.front_aux(pos.view(1, T), shard, NL)
    st = torch.cat([thr[0], on[0].float(), quota[0], og[0], nvl, s8, torch.zeros_like(nvl), torch.zeros_like(nvl)],
                   -1)
    k = _standalone(FK.qsa_front_bias_pool, tmp_path, monkeypatch)
    got = np.asarray(k[NPROG](sc[0].contiguous().numpy(), st.numpy())).astype(np.float32)
    want = SH.group_bias(SH._mask_from(masked, thr, on, quota), og)[0].float().numpy()
    assert np.array_equal(got, want)
    _check_bir(tmp_path)
