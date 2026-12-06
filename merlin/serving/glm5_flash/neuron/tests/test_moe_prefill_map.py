"""CPU tests (no device) of i15 plan 36's prefill routing map kernel `ops/moe_prefill_map_nki.prefill_map`
(`moe.prefill_map`, the production `wrap_nki(nki.jit(...))` call on the LNC2 grid under the NKI CPU simulator) and its
use by the prefill FFN (`moe.ffn_fp8_prefill` with MAP_KERNEL on). Run with a working directory under /tmp:

    cd /tmp && python3 -m pytest -q -p no:cacheprovider /workspace/glmflash/neuron/tests/test_moe_prefill_map.py

  bitwise   aff / tok / trips bit for bit the torch mapping `prefill_tiles(prefill_affinities(keep_routing(wts, keep),
            ids, w))` (its nkilib find_nonzero_indices + indexed_flatten under the simulator) AND a plain-Python
            construction, at M 2048 / 4096 / 8192 / 16384 on: synthetic routing (local-heavy, random pf_keep), hot (one
            uncopied slot routed from every row: cnt = M, nt = M / 128, its sentinel past the source tiles), all-padded
            (every weight 0: cnt 0, tok all -1), one active slot, ids equal to slot ids in every top-k column (ties),
            padded rows (plan 2's keep), int32 ids (the replicated router's)
  real      (needs /model) layer 3's router (real gate + bias) on M 4096 / 16384 ffn inputs, the real pf_slot_ids /
            pf_keep of the critical EP32 rank and two others
  det       two calls bit for bit
  dispatch  `ffn_fp8_prefill` with MAP_KERNEL on hands the routed kernel the same (aff, tok, trips) bits as the torch
            path (MAP_KERNEL off) and the same output (a stand-in kernel); M the kernel does not take falls back
  neff      (needs neuronx-cc) NKI -> NEFF for trn2 LNC2 + BIRSim at M 16384 (hot and synthetic): BIRSim outputs bitwise
            the reference; neuronx-cc's perf-sim estimate recorded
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

ROOT = Path(__file__).resolve().parents[5]
MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
EL, P = 10, 4096
SID = torch.tensor([3.0, 17, 40, 41, 100, 150, 200, 250, 287, 5])  # 9 table experts + a copy (any distinct ids)

pytestmark = pytest.mark.skipif(moe._PREFILL is None, reason="nki / nkilib / libtorch_neuronx_lite not importable")


def bits(t):
    return t.contiguous().view(torch.int32)


def synth_keep(seed: int, full=(0,)) -> torch.Tensor:
    """pf_keep-like [4096, 10] 0/1: slots in `full` keep every row (uncopied experts), the others a part (p mod P_s)."""
    keep = torch.ones(P, EL)
    p = torch.arange(P)
    for s in range(EL):
        if s not in full:
            ps = 2 + (s + seed) % 3
            keep[:, s] = ((p % ps) == (s % ps)).float()
    return keep


def routing(M: int, kind: str, seed: int = 0):
    """(wts [M, 8] fp32, ids [M, 8] fp32): distinct ids per row, weights in [0.05, 1.05) (0 on padded rows)."""
    g = torch.Generator().manual_seed(seed)
    score = torch.rand(M, 288, generator=g)
    if kind == "local":  # local-heavy: each slot's expert wins ~1/3 of the rows
        score[:, SID.long()] += (torch.rand(M, EL, generator=g) < 0.35).float() * 2
    elif kind == "hot":  # slot 0 from every row, the others sometimes
        score[:, SID.long()] += (torch.rand(M, EL, generator=g) < 0.2).float() * 2
        score[:, int(SID[0])] += 10
    elif kind == "one":  # only slot 6 ever selected (its rows: ~half)
        score[:, SID.long()] = -1
        score[:, int(SID[6])] += (torch.rand(M, generator=g) < 0.5).float() * 10
    elif kind == "ties":  # local ids in every top-k column: column j holds slot (row + j) % 10's id on most rows
        pass
    _, idx = torch.topk(score, 8, dim=-1)
    if kind == "ties":
        t = torch.arange(M).view(-1, 1)
        idx = SID.long()[(t + torch.arange(8).view(1, -1)) % EL]  # 8 distinct local ids, rotating over columns
        swap = torch.rand(M, generator=g) < 0.2
        idx[swap, 3] = 7  # a non-local id in column 3 on some rows
    wts = torch.rand(M, 8, generator=g) + 0.05
    if kind == "padded":
        wts.zero_()
    return wts, idx.to(torch.float32)


def python_map(wts, ids, sid, keep):
    """The specification in plain Python: (aff [M, EL], tok [NTr, 128], trips [3 EL, 1])."""
    M = wts.shape[0]
    aff = torch.zeros(M, EL)
    for s in range(EL):
        hit = ids == sid[s]
        aff[:, s] = torch.where(hit, wts, torch.zeros(())).sum(1)
    aff = torch.where(keep.repeat(-(-M // P), 1)[:M] != 0, aff, torch.zeros(()))
    NTr = moe.prefill_tile_capacity(M, EL)
    tok = torch.full((NTr, 128), -1, dtype=torch.int32)
    trips = torch.zeros(3 * EL, dtype=torch.int32)
    t = 0
    for s in range(EL):
        rows = torch.nonzero(aff[:, s] != 0).view(-1)
        nt = -(-len(rows) // 128)
        trips[s], trips[EL + s], trips[2 * EL + s] = int(len(rows) > 0), nt, t
        tok[t:t + nt].view(-1)[:len(rows)] = rows.to(torch.int32)
        t += nt + 1
    return aff, tok, trips.view(-1, 1)


def check(wts, ids, w, keep_rows=None):
    """The kernel vs the torch mapping vs plain Python, bit for bit. Returns the kernel's outputs."""
    M = wts.shape[0]
    wk = moe.keep_routing(wts, keep_rows)
    aff, tok, trips = moe.prefill_map(wk, ids, w)
    ra = moe.prefill_affinities(wk, ids.to(torch.float32), w)
    rtok, rtrips = moe.prefill_tiles(ra)
    pa, ptok, ptrips = python_map(wk, ids.to(torch.float32), w["pf_slot_ids"], w["pf_keep"])
    assert aff.dtype == torch.float32 and tok.dtype == torch.int32 and trips.dtype == torch.int32
    assert aff.shape == (M * EL, 1) and tok.shape == rtok.shape and trips.shape == (3 * EL, 1)
    assert torch.equal(bits(aff.view(M, EL)), bits(ra)) and torch.equal(bits(ra), bits(pa))
    assert torch.equal(trips, rtrips) and torch.equal(trips, ptrips), (trips.view(-1).tolist(), rtrips.view(-1).tolist())
    assert torch.equal(tok, rtok) and torch.equal(tok, ptok)
    return aff, tok, trips


CASES = [(M, kind) for M in (4096, 16384) for kind in ("local", "hot", "padded", "one", "ties")] + \
        [(2048, "local"), (8192, "hot"), (8192, "local")]


@pytest.mark.parametrize("M,kind", CASES)
def test_bitwise_vs_torch_mapping(M, kind):
    wts, ids = routing(M, kind, seed=M + len(kind))
    w = {"pf_slot_ids": SID.clone(), "pf_keep": synth_keep(M)}
    aff, tok, trips = check(wts, ids, w)
    t = trips.view(-1)
    if kind == "hot":
        assert int(t[0]) == 1 and int(t[EL]) == M // 128  # every row: nt = M / 128, the sentinel past the source
    if kind == "padded":
        assert int(t[:EL].sum()) == 0 and bool((tok == -1).all())
    if kind == "one":
        assert int(t[:EL].sum()) == 1 and int(t[6]) == 1


def test_padded_rows_and_int_ids():
    M = 16384
    wts, ids = routing(M, "local", seed=5)
    w = {"pf_slot_ids": SID.clone(), "pf_keep": synth_keep(1)}
    valid = torch.cat([torch.arange(4096) < n for n in (4096, 2500, 3900, 0)])
    check(wts, ids.to(torch.int32), w, keep_rows=valid.float().view(M, 1))


def test_deterministic():
    M = 16384
    wts, ids = routing(M, "local", seed=9)
    w = {"pf_slot_ids": SID.clone(), "pf_keep": synth_keep(2)}
    o1 = moe.prefill_map(wts, ids, w)
    o2 = moe.prefill_map(wts, ids, w)
    assert all(torch.equal(bits(a), bits(b)) for a, b in zip(o1, o2))


def test_supported_shapes():
    w = {"pf_slot_ids": SID.clone(), "pf_keep": synth_keep(0)}
    assert all(moe.map_kernel_ok(M, w) for M in (512, 2048, 4096, 8192, 16384))
    assert not any(moe.map_kernel_ok(M, w) for M in (100, 1025, 6144, 12288, 24576, 65536))  # i15 plan 41: 32768 ok
    assert not moe.map_kernel_ok(16384, {"slot_ids": SID[:9]})


@pytest.fixture(scope="module")
def real():
    if not os.path.isdir(MODEL_DIR):
        pytest.skip(f"no checkpoint at {MODEL_DIR}")
    from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL
    from merlin.serving.glm5_flash.neuron.tests.test_moe import ffn_input
    from merlin.serving.glm5_flash.reference.config import TextConfig
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    cfg = TextConfig.from_model_dir(MODEL_DIR)
    ck = Checkpoint(cfg.model_dir)
    L = 3
    x = ffn_input(ck, cfg, L, 16384)
    rw = {"gate": ck.raw(f"layers.{L}.mlp.gate.weight").to(torch.bfloat16),
          "bias": ck.raw(f"layers.{L}.mlp.gate.e_score_correction_bias").float()}
    wts, ids = moe.router(x, rw)
    owner = PL.owner(L)
    load = torch.bincount(torch.tensor([owner[int(e)] for e in ids.reshape(-1)]), minlength=32)
    crit = int(load.argmax())
    ranks = [crit, int(load.argmin()), (crit + 16) % 32]
    return wts, ids, {r: PL.prefill_slot_tensors(L, r) for r in ranks}


def test_real_layer3_routing(real):
    wts, ids, shards = real
    for rank, w in shards.items():
        for M in (4096, 16384):
            check(wts[:M], ids[:M].to(torch.float32), w)


def test_ffn_dispatch_hands_the_same_bits(monkeypatch):
    """`ffn_fp8_prefill` (10-slot shard): MAP_KERNEL on passes the routed kernel bit-identical (aff, tok, trips) and
    gives the same output as MAP_KERNEL off; an M the kernel does not take runs the torch mapping."""
    seen = []

    def standin(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips):
        seen.append((aff.clone(), tok.clone(), trips.clone()))
        return sh + aff.view(x.shape[0], -1).sum(1, keepdim=True)

    hs = 256
    g = torch.Generator().manual_seed(0)
    M = 4096
    wts, ids = routing(M, "local", seed=3)
    w = {"gate": torch.zeros(288, hs, dtype=torch.bfloat16), "pf_slot_ids": SID.clone(), "pf_keep": synth_keep(4),
         "sh_gu": (torch.randn(128, hs, generator=g) * 40).clamp(-224, 224).to(torch.float8_e4m3fn),
         "sh_gu_s": torch.rand(2, hs // 128, generator=g) * 1e-3,
         "sh_dn": (torch.randn(hs, 64, generator=g) * 40).clamp(-224, 224).to(torch.float8_e4m3fn),
         "sh_dn_s": torch.rand(hs // 128, 1, generator=g) * 1e-3}
    for k in moe.COPY_KEYS:
        w[k + "10"] = torch.zeros(EL, 4)
    monkeypatch.setattr(moe, "prefill_kernel_args",
                        lambda x, aff, w_, sh, tok, trips: (x, sh, aff.reshape(-1, 1), None, None, None, None, tok,
                                                            trips))
    x = torch.randn(M, hs, generator=g).to(torch.bfloat16)
    prev = moe.use_fp8_prefill_kernel(standin)
    try:
        outs = []
        for on in (False, True):
            monkeypatch.setattr(moe, "MAP_KERNEL", on)
            outs.append(moe.ffn_fp8_prefill(x, w, routing=(wts, ids)))
        monkeypatch.setattr(moe, "MAP_KERNEL", True)
        calls = []
        monkeypatch.setattr(moe, "prefill_map", lambda *a: calls.append(1))
        moe.ffn_fp8_prefill(x[:1000], w, routing=(wts[:1000], ids[:1000]))  # M 1000: the torch mapping
    finally:
        moe.use_fp8_prefill_kernel(prev)
    assert not calls
    (a0, t0, r0), (a1, t1, r1) = seen[0], seen[1]
    assert torch.equal(bits(a0), bits(a1)) and torch.equal(t0, t1) and torch.equal(r0, r1)
    assert torch.equal(outs[0], outs[1])


# --------------------------------------------------------------------------------------------- NEFF + BIRSim

_COMPILE = r"""
import json, os, sys, time, numpy as np, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops.moe_prefill_map_nki import prefill_map
from merlin.serving.glm5_flash.neuron.tests.test_moe_prefill_map import routing, synth_keep, python_map, SID
M, kind = int(sys.argv[2]), sys.argv[3]
wts, ids = routing(M, kind, seed=M + len(kind))
keep = synth_keep(M)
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
pa, ptok, ptrips = python_map(wts, ids, SID, keep)
aff = torch.from_numpy(o[0].astype(np.float32)).reshape(M, -1)
tok = torch.from_numpy(o[1].astype(np.int32)).reshape(ptok.shape)
trips = torch.from_numpy(o[2].astype(np.int32)).reshape(-1, 1)
res = dict(M=M, routing=kind, aff=bool(torch.equal(aff.view(torch.int32), pa.view(torch.int32))),
           tok=bool(torch.equal(tok, ptok)), trips=bool(torch.equal(trips, ptrips)), trace_s=round(t1 - t0, 1),
           neff_bir_s=round(t2 - t1, 1), neff_bytes=os.path.getsize(opts.output_path))
print("RESULT", json.dumps(res))
"""


def _sub_env(tmp_path):
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    return env


@pytest.mark.parametrize("M,kind", [(16384, "local"), (16384, "hot"), (4096, "ties")])
def test_neff_compile_birsim(M, kind, tmp_path):
    pytest.importorskip("neuronxcc")
    proc = subprocess.run([sys.executable, "-c", _COMPILE, str(ROOT), str(M), kind], env=_sub_env(tmp_path),
                          cwd=tmp_path, capture_output=True, text=True, timeout=2400)
    res = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT")]
    assert proc.returncode == 0 and res, proc.stdout[-3000:] + proc.stderr[-3000:]
    r = json.loads(res[0][len("RESULT "):])
    print(json.dumps(r), flush=True)
    assert r["aff"] and r["tok"] and r["trips"], r
