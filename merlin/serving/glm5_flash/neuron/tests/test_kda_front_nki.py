"""CPU tests (no device) of plan 22's prefill front kernel `ops/kda_front_nki.kda_front_tkg` (causal conv + SiLU + the
new conv state) through `kda._in_conv_nki` / `kda.kda_prefill(..., impl="nki_f")` under the NKI CPU simulator, plus a
neuronx-cc NEFF compile run by BIRSim (and perf-sim) of the kernel.

    python3 -m pytest -q glmflash/neuron/tests/test_kda_front_nki.py

(a) synthetic shard (fp32 taps that are NOT bf16 values: the exact three-part weight broadcast), T 128 / 512, n_valid
    T, mid-chunk, 0, 1, 2, 3, a non-zero incoming state: y against torch's `_in_conv` (fp32 rounding only), new_conv
    bitwise; T not a multiple of 128 (the padded path);
(b) real shards (layer 4 rank 7, layer 0 rank 0), T 512 / 2048: y and new_conv as (a); the composed block (impl
    "nki_f" vs impl "nki": the same core kernel) partial / ssm close, conv bitwise;
(c) rows >= n_valid are invisible: junk vs zero padding gives bitwise the same valid y rows and new_conv;
(d) NEFF compile + BIRSim at T 512 / 2048 against the simulator (y within fp32 rounding, new_conv bitwise), perf-sim
    span recorded.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import kda as K  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests import test_kda_prefill_nki as TT  # noqa: E402

_rel = TT._rel
Y_TOL = 1e-5  # y: fp32 products / adds in the same order; SiLU may differ by its last bits


FRONTS = tuple(K.FRONT_KERNELS)  # "nki_f" (blocked token-major), "nki_fc" (channel-major)


def _front_pair(x, w, conv, nv, impl="nki_f"):
    n = torch.tensor([nv], dtype=torch.int64)
    yin0, y0, c0 = K._in_conv(x, w, conv, n, K.NKI_BARRIERS)
    yin1, y1, c1 = K._in_conv_nki(x, w, conv, n, impl)
    assert torch.equal(yin0, yin1)
    return (y0, c0), (y1, c1)


def _check(y0, c0, y1, c1, ctx):
    e = dict(ctx, y_rel=_rel(y1, y0), y_max=float((y1 - y0).abs().max()), conv_bitwise=bool(torch.equal(c1, c0)),
             shape_ok=y1.shape == y0.shape and c1.shape == c0.shape and c1.dtype == c0.dtype)
    print(json.dumps(e), flush=True)
    assert e["shape_ok"] and e["conv_bitwise"] and e["y_rel"] <= Y_TOL and bool(y1.isfinite().all()), e


@pytest.mark.parametrize("T,nv", [(128, 128), (128, 0), (128, 1), (128, 2), (128, 3), (512, 300), (512, 512),
                                  (512, 4), (200, 150), (200, 200)])
@pytest.mark.parametrize("impl", FRONTS)
def test_synthetic_front(T, nv, impl):
    w = TT.synthetic_shard(saturate=False)
    assert not torch.equal(w["conv"], w["conv"].to(torch.bfloat16).float())  # taps that are not bf16 values
    g = torch.Generator().manual_seed(T + nv)
    x = (torch.randn(T, 4096, generator=g) * 0.5).to(torch.bfloat16)
    conv, _ = TT.state(8, nv)
    (y0, c0), (y1, c1) = _front_pair(x, w, conv, nv, impl)
    _check(y0, c0, y1, c1, dict(kind="front_synthetic", impl=impl, T=T, nv=nv))


@pytest.mark.parametrize("layer,rank,T,nv", [(4, 7, 512, 300), (0, 0, 2048, 1500), (4, 7, 2048, 2048)])
@pytest.mark.parametrize("impl", FRONTS)
def test_real_shard_front(layer, rank, T, nv, impl):
    ck = TT.checkpoint()
    w = K.shard_kda(ck, layer, rank, 8)
    x = TT.block_inputs(ck, layer, T, seed=T + nv)
    conv, _ = TT.state(8, layer + rank)
    (y0, c0), (y1, c1) = _front_pair(x, w, conv, nv, impl)
    _check(y0, c0, y1, c1, dict(kind="front_real", impl=impl, layer=layer, rank=rank, T=T, nv=nv))


@pytest.mark.parametrize("layer,rank,T,nv", [(4, 7, 512, 300), (4, 0, 4096, 3000)])
@pytest.mark.parametrize("impl", FRONTS)
def test_real_shard_composed(layer, rank, T, nv, impl):
    ck = TT.checkpoint()
    w = K.shard_kda(ck, layer, rank, 8)
    x = TT.block_inputs(ck, layer, T, seed=T + nv)
    conv, ssm = TT.state(8, layer + rank)
    n = torch.tensor(nv, dtype=torch.int32)
    o0, c0, s0 = K.kda_prefill(x, w, conv, ssm, n, impl="nki")
    o1, c1, s1 = K.kda_prefill(x, w, conv, ssm, n, impl=impl)
    e = dict(kind="composed_real", impl=impl, layer=layer, rank=rank, T=T, nv=nv, out_rel=_rel(o1[:nv], o0[:nv]),
             ssm_rel=_rel(s1, s0), conv_bitwise=bool(torch.equal(c1, c0)))
    print(json.dumps(e), flush=True)
    assert e["conv_bitwise"] and e["out_rel"] <= 1e-3 and e["ssm_rel"] <= 1e-5, e


@pytest.mark.parametrize("T,nv", [(256, 200), (512, 130)])
@pytest.mark.parametrize("impl", FRONTS)
def test_padding_rows_invisible(T, nv, impl):
    w = TT.synthetic_shard(saturate=False)
    g = torch.Generator().manual_seed(nv)
    x = (torch.randn(T, 4096, generator=g) * 0.5).to(torch.bfloat16)
    xj = x.clone()
    xj[nv:] = (torch.randn(T - nv, 4096, generator=g) * 3.0).to(torch.bfloat16)
    x[nv:] = 0
    conv, _ = TT.state(8, 3)
    n = torch.tensor([nv], dtype=torch.int64)
    _, ya, ca = K._in_conv_nki(x, w, conv, n, impl)
    _, yb, cb = K._in_conv_nki(xj, w, conv, n, impl)
    assert torch.equal(ya[:nv], yb[:nv]) and torch.equal(ca, cb)


def test_impl_registered():
    assert "nki_f" in K.IMPLS["kda_prefill"] and "nki_fc" in K.IMPLS["kda_prefill"]
    args = K.front_kernel_args(torch.zeros(256, 3336, dtype=torch.bfloat16), torch.zeros(3, 3072),
                               {"conv": torch.zeros(4, 3072)}, torch.tensor([2]))
    assert int(args[3]) == 0 and args[4].tolist() == [[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                                                      [0, 0, 0]]
    args = K.front_kernel_args(torch.zeros(256, 3336, dtype=torch.bfloat16), torch.zeros(3, 3072),
                               {"conv": torch.zeros(4, 3072)}, torch.tensor([256]))
    assert int(args[3]) == 253 and args[4].tolist() == [[0, 0, 0]] * 3 + [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


# --------------------------------------------------------------------------------------------- (d) NEFF + BIRSim

_COMPILE = r"""
import glob, json, os, sys, tempfile, numpy as np, ml_dtypes, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops import kda as K
from merlin.serving.glm5_flash.neuron.ops import kda_front_nki as KF
from merlin.serving.glm5_flash.neuron.tests import test_kda_prefill_nki as TT
T, nv, birsim, perf = (int(a) for a in sys.argv[2:6])
kda_front_tkg = getattr(KF, sys.argv[6])
w = TT.synthetic_shard(saturate=False)
g = torch.Generator().manual_seed(T)
x = (torch.randn(T, 4096, generator=g) * 0.5).to(torch.bfloat16)
conv, _ = TT.state(8, 1)
nvt = torch.tensor([nv], dtype=torch.int64)
yin, y0, c0 = K._in_conv(x, w, conv, nvt, K.NKI_BARRIERS)
args = K.front_kernel_args(yin, conv, w, nvt)
names = ("yin", "convst", "conv_w", "ctl", "sel")
bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
ins = {n: (bf(a) if a.dtype == torch.bfloat16 else a.contiguous().numpy()) for n, a in zip(names, args)}
art = tempfile.mkdtemp(prefix=f"kda_front_T{T}_")
k = CompileKernel(func=kda_front_tkg, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=bool(birsim))
opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
               **({"neuronx_cc_backend_opts": ("--enable-perf-sim",)} if perf else {}))
nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                            enable_cache=False)
compiled = _compile_bir_to_neff(nir, opts, ins)
res = dict(T=T, n_valid=nv, neff_bytes=os.path.getsize(opts.output_path))
if birsim:
    yb, cb = (np.asarray(o) for o in compiled.birsim_outputs[:2])
    y = torch.from_numpy(np.asarray(yb, dtype=np.float32).reshape(T, 3072))
    c = torch.from_numpy(np.frombuffer(cb.tobytes(), dtype=np.uint16).astype(np.int32).reshape(3, 3072)).to(torch.int16)
    res.update(y_vs_torch=TT._rel(y, y0), y_max=float((y - y0).abs().max()),
               conv_bitwise=bool(torch.equal(c, c0.contiguous().view(torch.int16))), finite=bool(y.isfinite().all()))
if perf:
    spans, engines = {}, {}
    for f in sorted(glob.glob(os.path.join(art, "perf_sim.nc0*_sg00.sg0000.Block1.json"))):
        ev = json.load(open(f))["engine_events"]
        t0 = min(e["start_ts"] for v in ev.values() for e in v)
        t1 = max(e["start_ts"] + e["duration_ns"] for v in ev.values() for e in v)
        core = os.path.basename(f).split(".")[1].split("_")[0]
        spans[core] = round((t1 - t0) / 1e3, 2)
        engines[core] = {n: dict(n=len(l), busy_us=round(sum(e["duration_ns"] for e in l) / 1e3, 2))
                         for n, l in ev.items()}
    res.update(perf_sim_span_us=spans, engines=engines)
print("RESULT", json.dumps(res))
"""


def _compile(T, nv, birsim, perf, tmp_path, fn="kda_front_tkg"):
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    p = subprocess.run([sys.executable, "-c", _COMPILE, str(TT.ROOT), str(T), str(nv), str(int(birsim)),
                        str(int(perf)), fn], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=3000)
    res = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")]
    assert p.returncode == 0 and res, p.stdout[-3000:] + p.stderr[-3000:]
    return json.loads(res[0][len("RESULT "):])


@pytest.mark.parametrize("fn,T,nv", [("kda_front_tkg", 512, 300), ("kda_front_tkg", 2048, 2),
                                     ("kda_front_tkg", 2048, 1500), ("kda_front_tkg_cm", 1024, 700),
                                     ("kda_front_tkg_cm", 2048, 2), ("kda_front_tkg_cm", 2048, 1500)])
def test_neff_compile_and_birsim(fn, T, nv, tmp_path):
    pytest.importorskip("neuronxcc")
    r = _compile(T, nv, True, False, tmp_path, fn)
    print(json.dumps(r), flush=True)
    assert r["finite"] and r["conv_bitwise"] and r["y_vs_torch"] <= Y_TOL, r


@pytest.mark.parametrize("fn", ["kda_front_tkg", "kda_front_tkg_cm"])
def test_neff_perf_sim_T2048(fn, tmp_path):
    pytest.importorskip("neuronxcc")
    r = _compile(2048, 2048, False, True, tmp_path, fn)
    print("PERF", json.dumps(r), flush=True)
    assert max(r["perf_sim_span_us"].values()) <= 2000.0, r


@pytest.mark.parametrize("T,nv", [(4096, 2931), (4096, 2049), (4096, 2050), (4096, 2051), (4096, 2048), (3072, 2999)])
def test_service_chunk_zero_state(T, nv):
    """The engine's first chunk of a request (start 0: zero conv / ssm, n_valid inside the second 2048-row token block,
    padding rows = token 0's activations, as the isolation check's ~2931-token passkey prompts): the two front kernels
    bitwise each other, the conv state bitwise impl "nki" (torch front), partial / ssm within the CPU's SiLU rounding
    (on device the fronts are bitwise impl "nki": j48, j50, and the engine probe j61)."""
    ck = TT.checkpoint()
    w = K.shard_kda(ck, 4, 5, 8)
    x = TT.block_inputs(ck, 4, T, seed=nv)
    x[nv:] = x[0]
    conv = torch.zeros(3, 3 * 1024, dtype=torch.bfloat16)
    ssm = torch.zeros(8, 128, 128)
    n = torch.tensor([nv], dtype=torch.int32)
    o0, c0, s0 = K.kda_prefill(x, w, conv, ssm, n, impl="nki")
    o1, c1, s1 = K.kda_prefill(x, w, conv, ssm, n, impl="nki_f")
    o2, c2, s2 = K.kda_prefill(x, w, conv, ssm, n, impl="nki_fc")
    e = dict(T=T, nv=nv, fronts_bitwise=bool(torch.equal(o1, o2) and torch.equal(c1, c2) and torch.equal(s1, s2)),
             conv_bitwise=bool(torch.equal(c1, c0)), out_rel=_rel(o1[:nv], o0[:nv]), ssm_rel=_rel(s1, s0))
    print(json.dumps(e), flush=True)
    assert e["fronts_bitwise"] and e["conv_bitwise"] and e["out_rel"] <= 1e-3 and e["ssm_rel"] <= 1e-5, e


@pytest.mark.parametrize("start", [0, 4096])
def test_engine_body_stale_slot(start):
    """The engine's KDA prefill body (`bench_kda._engine_body`: the slot's conv / ssm x keep, kda_prefill, the slot
    written back) on pools holding a NON-zero stale state of an earlier request: at start 0 the stale state must not
    reach any output (keep = 0), at start > 0 it is the incoming state; the two front kernels bitwise each other and
    the conv pool bitwise impl "nki"."""
    from merlin.serving.glm5_flash.neuron.bench import bench_kda as BK

    ck = TT.checkpoint()
    w = K.shard_kda(ck, 4, 2, 8)
    T, nv = 4096, 2930
    x = TT.block_inputs(ck, 4, T, seed=5)
    x[nv:] = x[0]
    g = torch.Generator().manual_seed(9)
    cpool0 = (torch.randn(17, 3, 3072, generator=g) * 3.0).to(torch.bfloat16)
    cpool0[3, 0, :8] = -cpool0[3, 0, :8].abs()  # negative stale values: x 0 gives -0.0
    spool0 = torch.randn(17, 8, 128, 128, generator=g)
    slot = torch.tensor([3], dtype=torch.int32)
    outs = {}
    for impl in ("nki", "nki_f", "nki_fc"):
        cp, sp = cpool0.clone(), spool0.clone()
        part = BK._engine_body(impl)(x, w, cp, sp, slot, torch.tensor(start, dtype=torch.int32),
                                     torch.tensor(nv, dtype=torch.int32))
        outs[impl] = (part, cp, sp)
    if start == 0:  # a fresh state: the same as zero pools
        cz, sz = torch.zeros_like(cpool0), torch.zeros_like(spool0)
        pz = BK._engine_body("nki_fc")(x, w, cz, sz, slot, torch.tensor(0, dtype=torch.int32),
                                       torch.tensor(nv, dtype=torch.int32))
        assert torch.equal(pz[:nv], outs["nki_fc"][0][:nv]) and torch.equal(cz[3], outs["nki_fc"][1][3])
        assert torch.equal(sz[3], outs["nki_fc"][2][3])
    (p1, c1, s1), (p2, c2, s2), (p0, c0, s0) = outs["nki_f"], outs["nki_fc"], outs["nki"]
    e = dict(start=start, fronts_bitwise=bool(torch.equal(p1, p2) and torch.equal(c1, c2) and torch.equal(s1, s2)),
             conv_pool_bitwise_nki=bool(torch.equal(c2, c0)), part_rel=_rel(p2[:nv], p0[:nv]), ssm_rel=_rel(s2, s0))
    print(json.dumps(e), flush=True)
    assert e["fronts_bitwise"] and e["conv_pool_bitwise_nki"] and e["part_rel"] <= 1e-3 and e["ssm_rel"] <= 1e-5, e
