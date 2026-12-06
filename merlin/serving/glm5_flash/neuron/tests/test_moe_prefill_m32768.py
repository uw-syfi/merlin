"""CPU tests (no device) of i15 plan 41's prefill MoE at M 32768 gathered rows (4 DP groups x the 8192-row chunk):

  map       the map kernel `moe_prefill_map_nki.prefill_map` at M 32768 (two pieces of 16384 rows, PIECE) under the NKI
            CPU simulator, bit for bit `moe.prefill_tiles(moe.prefill_affinities(...))` (`prefill_tiles_pieces`: the
            nkilib mapping per piece, merged) AND a plain-Python construction of the piecewise tiling, on synthetic
            routing (local-heavy, hot: one uncopied slot from every row, all-padded, one active slot, ties) and padded
            rows (plan 2's keep); M 16384 and below keep their single-piece tiling (test_moe_prefill_map.py)
  rows      `ffn_fp8_prefill` at M 32768, native (one map + one kernel call) vs split (PREFILL_LARGE_M "split": two
            M 16384 calls) on a stand-in kernel that applies the tile list (every routed (row, slot) pair exactly once,
            pads skipped, asserting each routed (row, slot) pair is visited once): bitwise per row
  dispatch  map_kernel_ok / prefill_kernel_name / the split fallback when the map kernel does not apply
  neff      (needs neuronx-cc) NKI -> NEFF for trn2 LNC2 + BIRSim of the map kernel at M 32768: bitwise the reference

    cd /tmp && python3 -m pytest -q -p no:cacheprovider /workspace/glmflash/neuron/tests/test_moe_prefill_m32768.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import moe  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.test_moe_prefill_map import EL, SID, bits, routing, synth_keep  # noqa: E402

ROOT = Path(__file__).resolve().parents[5]
M2 = 32768
PIECE = moe.PREFILL_MAX_M

pytestmark = pytest.mark.skipif(moe._PREFILL is None, reason="nki / nkilib / libtorch_neuronx_lite not importable")


def python_map_pieces(wts, ids, sid, keep):
    """The specification in plain Python: (aff [M, EL], tok [NTr, 128], trips [3 EL, 1]); slot s's tiles are its routed
    rows of piece 0 (rows [0, 16384)) in ceil(n0 / 128) tiles, then those of piece 1 in ceil(n1 / 128) tiles, each
    piece's last tile -1 padded, then the sentinel."""
    M = wts.shape[0]
    P = keep.shape[0]
    aff = torch.zeros(M, EL)
    for s in range(EL):
        aff[:, s] = torch.where(ids == sid[s], wts, torch.zeros(())).sum(1)
    aff = torch.where(keep.repeat(-(-M // P), 1)[:M] != 0, aff, torch.zeros(()))
    NTr = moe.prefill_tile_capacity(M, EL)
    tok = torch.full((NTr, 128), -1, dtype=torch.int32)
    trips = torch.zeros(3 * EL, dtype=torch.int32)
    t = 0
    for s in range(EL):
        trips[2 * EL + s] = t
        nt = 0
        for b in range(0, M, PIECE):
            rows = b + torch.nonzero(aff[b:b + PIECE, s] != 0).view(-1)
            n = -(-len(rows) // 128)
            tok[t:t + n].view(-1)[:len(rows)] = rows.to(torch.int32)
            t += n
            nt += n
        trips[s], trips[EL + s] = int(bool((aff[:, s] != 0).any())), nt
        t += 1
    return aff, tok, trips.view(-1, 1)


def check(wts, ids, w, keep_rows=None):
    M = wts.shape[0]
    wk = moe.keep_routing(wts, keep_rows)
    aff, tok, trips = moe.prefill_map(wk, ids, w)
    ra = moe.prefill_affinities(wk, ids.to(torch.float32), w)
    rtok, rtrips = moe.prefill_tiles(ra)  # M > 16384: prefill_tiles_pieces
    pa, ptok, ptrips = python_map_pieces(wk, ids.to(torch.float32), w["pf_slot_ids"], w["pf_keep"])
    assert aff.shape == (M * EL, 1) and tok.shape == ptok.shape and trips.shape == (3 * EL, 1)
    assert torch.equal(bits(aff.view(M, EL)), bits(ra)) and torch.equal(bits(ra), bits(pa))
    assert torch.equal(rtrips, ptrips) and torch.equal(rtok, ptok)
    assert torch.equal(trips, ptrips), (trips.view(-1).tolist(), ptrips.view(-1).tolist())
    assert torch.equal(tok, ptok)
    return aff, tok, trips


@pytest.mark.parametrize("kind", ["local", "hot", "padded", "one", "ties"])
def test_map_m32768_bitwise(kind):
    wts, ids = routing(M2, kind, seed=41 + len(kind))
    w = {"pf_slot_ids": SID.clone(), "pf_keep": synth_keep(7)}
    aff, tok, trips = check(wts, ids, w)
    t = trips.view(-1)
    if kind == "hot":  # slot 0 on every row: 128 tiles per piece, 256 in all
        assert int(t[0]) == 1 and int(t[EL]) == M2 // 128
    if kind == "padded":
        assert int(t[:EL].sum()) == 0 and bool((tok == -1).all())


def test_map_m32768_padded_rows_and_int_ids():
    wts, ids = routing(M2, "local", seed=6)
    w = {"pf_slot_ids": SID.clone(), "pf_keep": synth_keep(1)}
    valid = torch.cat([torch.arange(8192) < n for n in (8192, 6600, 7900, 0)])
    check(wts, ids.to(torch.int32), w, keep_rows=valid.float().view(M2, 1))


def test_supported_shapes():
    w = {"pf_slot_ids": SID.clone(), "pf_keep": synth_keep(0)}
    assert all(moe.map_kernel_ok(M, w) for M in (512, 4096, 16384, 32768))
    assert not any(moe.map_kernel_ok(M, w) for M in (16896, 24576, 32256, 65536))
    assert moe.prefill_kernel_name(32768) == "fp8_prefill_ipr"
    assert moe.PREFILL_BF16[moe.prefill_kernel_name(32768)] == "fp8_prefill_iprbh"
    with pytest.raises(ValueError):
        moe.prefill_kernel_name(32769)


def _tile_standin(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
    """Applies the tile list as the kernel does: for every slot s and every row t in its nt_s tiles (-1 skipped),
    out[t] += (s + 1) * aff[t, s] (fp32, slot order); also asserts every routed (row, slot) pair appears once."""
    M = x.shape[0]
    a = aff.view(M, EL)
    out = sh.clone().float()
    tr = trips.view(-1)
    seen = torch.zeros(M, EL, dtype=torch.int32)
    for s in range(EL):
        nt, f0 = int(tr[EL + s]), int(tr[2 * EL + s])
        rows = tok[f0:f0 + nt].reshape(-1)
        rows = rows[rows >= 0].long()
        seen[rows, s] += 1
        out[rows] += (s + 1) * a[rows, s:s + 1]
        assert bool((tok[f0 + nt] == -1).all())  # the sentinel
    assert torch.equal(seen, (a != 0).to(torch.int32))
    return out.to(sh.dtype)


def _shard(hs, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = {"gate": torch.zeros(288, hs, dtype=torch.bfloat16), "pf_slot_ids": SID.clone(), "pf_keep": synth_keep(4),
         "sh_gu": (torch.randn(128, hs, generator=g) * 40).clamp(-224, 224).to(torch.float8_e4m3fn),
         "sh_gu_s": torch.rand(2, hs // 128, generator=g) * 1e-3,
         "sh_dn": (torch.randn(hs, 64, generator=g) * 40).clamp(-224, 224).to(torch.float8_e4m3fn),
         "sh_dn_s": torch.rand(hs // 128, 1, generator=g) * 1e-3}
    for k in moe.COPY_KEYS:
        w[k + "10"] = torch.zeros(EL, 4)
    return w


@pytest.mark.parametrize("bf16", [False, True])
def test_native_vs_split_rows_bitwise(monkeypatch, bf16):
    hs = 256
    w = _shard(hs)
    wts, ids = routing(M2, "local", seed=11)
    valid = torch.cat([torch.arange(8192) < n for n in (8192, 6600, 7900, 0)]).float().view(M2, 1)
    x = torch.randn(M2, hs, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    monkeypatch.setattr(moe, "prefill_kernel_args",
                        lambda x_, aff, w_, sh, tok, trips: (x_, sh, aff.reshape(-1, 1), None, None, None, None, tok,
                                                             trips))
    calls = []

    def standin(*a):
        calls.append(a[0].shape[0])
        return _tile_standin(*a)

    prev = moe.use_fp8_prefill_kernel(standin)
    try:
        outs = {}
        for mode in ("native", "split"):
            monkeypatch.setattr(moe, "PREFILL_LARGE_M", mode)
            outs[mode] = moe.ffn_fp8_prefill(x, w, routing=(moe.keep_routing(wts, valid), ids), bf16=bf16)
    finally:
        moe.use_fp8_prefill_kernel(prev)
    assert calls == [M2, PIECE, PIECE]
    assert outs["native"].dtype == (torch.bfloat16 if bf16 else torch.float32)
    assert torch.equal(bits(outs["native"].float()), bits(outs["split"].float()))


def test_split_fallback_when_the_map_kernel_does_not_apply(monkeypatch):
    """A shard without the prefill copy slot has no map kernel: M 32768 runs as two M 16384 calls."""
    calls = []
    monkeypatch.setattr(moe, "_ffn_fp8_prefill_split", lambda *a: calls.append(a[0].shape[0]) or "split")
    w = _shard(256)
    w.pop("pf_slot_ids")
    x = torch.zeros(M2, 256, dtype=torch.bfloat16)
    assert moe.ffn_fp8_prefill(x, w, routing=(torch.zeros(M2, 8), torch.zeros(M2, 8))) == "split"
    assert calls == [M2]


# --------------------------------------------------------------------------------------------- NEFF + BIRSim

_COMPILE = r"""
import json, os, sys, time, numpy as np, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops.moe_prefill_map_nki import prefill_map
from merlin.serving.glm5_flash.neuron.tests.test_moe_prefill_map import routing, synth_keep, SID
from merlin.serving.glm5_flash.neuron.tests.test_moe_prefill_m32768 import python_map_pieces
M, kind = int(sys.argv[2]), sys.argv[3]
wts, ids = routing(M, kind, seed=41 + len(kind))
keep = synth_keep(7)
ins = dict(wts=wts.numpy(), ids=ids.numpy(), sid=SID.numpy(), keep=keep.numpy())
art = os.path.join(os.getcwd(), f"neff_map_M{M}_{kind}")
k = CompileKernel(func=prefill_map, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=True)
opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
               neuronx_cc_backend_opts=("--enable-perf-sim",))
t0 = time.time()
nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                            enable_cache=False)
t1 = time.time()
compiled = _compile_bir_to_neff(nir, opts, ins)
t2 = time.time()
o = [np.asarray(v) for v in compiled.birsim_outputs]
pa, ptok, ptrips = python_map_pieces(wts, ids, SID, keep)
aff = torch.from_numpy(o[0].astype(np.float32)).reshape(M, -1)
tok = torch.from_numpy(o[1].astype(np.int32)).reshape(ptok.shape)
trips = torch.from_numpy(o[2].astype(np.int32)).reshape(-1, 1)
res = dict(M=M, routing=kind, aff=bool(torch.equal(aff.view(torch.int32), pa.view(torch.int32))),
           tok=bool(torch.equal(tok, ptok)), trips=bool(torch.equal(trips, ptrips)), trace_s=round(t1 - t0, 1),
           neff_bir_s=round(t2 - t1, 1), neff_bytes=os.path.getsize(opts.output_path))
print("RESULT", json.dumps(res))
"""


@pytest.mark.parametrize("kind", ["hot", "local"])
def test_neff_compile_birsim_m32768(kind, tmp_path):
    pytest.importorskip("neuronxcc")
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    proc = subprocess.run([sys.executable, "-c", _COMPILE, str(ROOT), str(M2), kind], env=env, cwd=tmp_path,
                          capture_output=True, text=True, timeout=3600)
    res = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT")]
    assert proc.returncode == 0 and res, proc.stdout[-3000:] + proc.stderr[-3000:]
    r = json.loads(res[0][len("RESULT "):])
    print(json.dumps(r), flush=True)
    assert r["aff"] and r["tok"] and r["trips"], r
