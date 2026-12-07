"""CPU tests (no device) of plan 5's KDA prefill kernels `ops/kda_prefill_nki.kda_prefill_tkg2` (software-pipelined,
the conv in torch: the default impl "nki") and `kda_prefill_tkg3` (the same core with the causal conv + SiLU
in-kernel: impl "nki3") through `kda.kda_prefill(..., impl=...)` under the NKI CPU simulator, plus neuronx-cc NEFF
compiles run by BIRSim (the simulator accepted two programs that BIRSim and the device reject or compute differently: PSUM accumulation
across interleaved writes of one bank, a stationary with two free dimensions; kda.md "Plan 5").

    python3 -m pytest -q glmflash/neuron/tests/test_kda_prefill_tkg2.py

References: the retained kernel (impl "nki_r10", round 10's `kda_prefill_tkg`), the CPU stand-in for the compiled
torch block (`kda_compiled_torch.compiled_torch_prefill`, the numerical reference) and the fp32 torch math
(`kda.kda_prefill_reference`).

(a) real shards (layers 0 / 4, tp 8, ranks 0 / 7), T 512 / 2048 / 4096 (two token blocks), a non-zero incoming conv and
    ssm, padding mid-chunk / at a chunk boundary / inside the second token block: against the stand-in (partial
    <= 1e-3, ssm <= 1e-5, conv bitwise), the fp32 reference (<= 2e-2) and the retained kernel (impl "nki": ssm bitwise);
(b) padding rows are invisible (random vs zero padding: bitwise valid outputs, conv, ssm); n_valid 0 leaves the state
    bitwise unchanged;
(c) NEFF compile + BIRSim at T 128 / 512 (real shards) against the simulator and the stand-in;
(d) trace-time rules: every DMA a static dma_copy between HBM and SBUF (no runtime offset, no dma_transpose, non-zero
    partition step); every chunk-core TensorE operand fp32 (bf16 only in the gate GEMMs, the bf16 conv-window
    transposes of tkg3 and the exact 0/1 mask builders); the only fp32 -> bf16 rounding is z.
"""

from __future__ import annotations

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
from merlin.serving.glm5_flash.neuron.tests.kda_compiled_torch import compiled_torch_prefill  # noqa: E402

IMPLS = ("nki", "nki3")  # the default (kda_prefill_tkg2) and the conv-in-kernel variant
_rel = TT._rel


def _run(x, w, conv, ssm, nv, impl):
    return K.kda_prefill(x, w, conv, ssm, torch.tensor(nv, dtype=torch.int32), impl=impl)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("layer,rank,T,nv", [(4, 7, 512, 300), (0, 0, 512, 256), (4, 0, 2048, 1500),
                                             (0, 7, 2048, 2048), (4, 7, 4096, 3096)])
def test_real_shard_against_references(impl, layer, rank, T, nv):
    ck = TT.checkpoint()
    w = K.shard_kda(ck, layer, rank, 8)
    x = TT.block_inputs(ck, layer, T, seed=T + nv)
    conv, ssm = TT.state(8, layer + rank)
    o, c, s = _run(x, w, conv, ssm, nv, impl)
    n = torch.tensor(nv, dtype=torch.int32)
    ot, ct, st = compiled_torch_prefill(x, w, conv, ssm, n)
    orf, crf, srf = K.kda_prefill_reference(x, w, conv, ssm, n)
    o0, c0, s0 = _run(x, w, conv, ssm, nv, "nki_r10")
    e = dict(impl=impl, layer=layer, rank=rank, T=T, n_valid=nv, out_vs_ct=_rel(o[:nv], ot[:nv]), ssm_vs_ct=_rel(s, st),
             out_vs_fp32=_rel(o[:nv], orf[:nv]), ssm_vs_fp32=_rel(s, srf), conv_vs_fp32=_rel(c.float(), crf),
             out_vs_r10=_rel(o[:nv], o0[:nv]), ssm_vs_r10=_rel(s, s0), ssm_bitwise_r10=bool(torch.equal(s, s0)))
    ok = (e["out_vs_ct"] <= 1e-3 and e["ssm_vs_ct"] <= 1e-5 and torch.equal(c, ct) and torch.equal(c, c0)
          and e["out_vs_fp32"] <= TT.TOL and e["ssm_vs_fp32"] <= TT.TOL and e["conv_vs_fp32"] <= TT.TOL_CONV
          and bool(o.isfinite().all() and s.isfinite().all()))
    if impl == "nki":  # the same core arithmetic as the retained kernel: the state bitwise
        ok = ok and e["ssm_bitwise_r10"] and e["out_vs_r10"] <= 1e-4
    TT._record(dict(kind="tkg2_real_shard", **e, ok=ok))
    assert ok, e


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("nv", [200, 192])
def test_padding_content_is_invisible(impl, nv):
    w = TT.synthetic_shard(saturate=False)
    g = torch.Generator().manual_seed(nv)
    x = (torch.randn(256, 4096, generator=g) * 0.5).to(torch.bfloat16)
    x0 = x.clone()
    x0[nv:] = 0
    conv, ssm = TT.state(8, 3)
    a = _run(x, w, conv, ssm, nv, impl)
    b = _run(x0, w, conv, ssm, nv, impl)
    assert torch.equal(a[0][:nv], b[0][:nv]) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])


@pytest.mark.parametrize("impl", IMPLS)
def test_n_valid_zero_leaves_the_state_bitwise(impl):
    w = TT.synthetic_shard(saturate=False)
    x = (torch.randn(128, 4096, generator=torch.Generator().manual_seed(1)) * 0.5).to(torch.bfloat16)
    conv, ssm = TT.state(8, 9)
    _, c, s = _run(x, w, conv, ssm, 0, impl)
    assert torch.equal(c, conv) and torch.equal(s, ssm)


@pytest.mark.parametrize("impl", IMPLS)
def test_saturated_gate(impl):
    """g = -5 on every channel, beta ~ 1: every anchored factor at its bound."""
    w = TT.synthetic_shard(saturate=True)
    g = torch.Generator().manual_seed(11)
    x = (torch.randn(256, 4096, generator=g) * 0.3 + 0.05).to(torch.bfloat16)
    conv, ssm = TT.state(8, 4)
    n = torch.tensor(256, dtype=torch.int32)
    o, c, s = _run(x, w, conv, ssm, 256, impl)
    ot, ct, st = compiled_torch_prefill(x, w, conv, ssm, n)
    assert _rel(o, ot) <= 1e-3 and _rel(s, st) <= 1e-5 and torch.equal(c, ct), (_rel(o, ot), _rel(s, st))


# --------------------------------------------------------------------------------------------- (c) NEFF + BIRSim

_COMPILE = r"""
import json, os, sys, tempfile, numpy as np, ml_dtypes, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops import kda as K
from merlin.serving.glm5_flash.neuron.ops import kda_prefill_nki as KN
from merlin.serving.glm5_flash.neuron.tests import test_kda_prefill_nki as TT
from merlin.serving.glm5_flash.neuron.tests.kda_compiled_torch import compiled_torch_prefill
impl, T, nv, layer, rank = sys.argv[2], *(int(a) for a in sys.argv[3:7])
kern = getattr(KN, K.PREFILL_KERNEL if impl == "nki" else K.PREFILL_KERNEL_NAMES[impl])
w = K.shard_kda(TT.checkpoint(), layer, rank, 8)
x = TT.block_inputs(TT.checkpoint(), layer, T, seed=T + nv)
conv, ssm = TT.state(8, layer + rank)
nvt = torch.tensor([nv], dtype=torch.int64)
yin, y, _ = K._in_conv(x, w, conv, nvt, K.NKI_BARRIERS)
if impl in K.CONV_IN_KERNEL:
    args, names = K.prefill_kernel_args3(yin, conv, w, ssm, nvt), ("yin", "convst", "wcm", "f_b", "g_b", "aux", "ssm")
else:
    args, names = K.prefill_kernel_args(y, yin, w, ssm, nvt), ("y", "yin", "f_b", "g_b", "aux", "ssm")
bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
ins = {n: (bf(a) if a.dtype == torch.bfloat16 else a.contiguous().numpy()) for n, a in zip(names, args)}
art = tempfile.mkdtemp(prefix=f"tkg2_{impl}_T{T}_")
k = CompileKernel(func=kern, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=True)
opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"))
nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                            enable_cache=False)
compiled = _compile_bir_to_neff(nir, opts, ins)
zb, sb = (np.asarray(o) for o in compiled.birsim_outputs[:2])
z = torch.from_numpy(np.frombuffer(zb.tobytes(), dtype=ml_dtypes.bfloat16).astype(np.float32).reshape(T, 1024))
S = torch.from_numpy(np.asarray(sb, dtype=np.float32).reshape(8, 128, 128))
os.environ["NKI_SIMULATOR"] = "1"
zs, Ss = K.prefill_kernel(impl)(*args)
out = torch.nn.functional.linear(z.to(torch.bfloat16), w["o_proj"])
n = torch.tensor(nv, dtype=torch.int32)
ot, _, st = compiled_torch_prefill(x, w, conv, ssm, n)
print("RESULT", json.dumps(dict(impl=impl, T=T, n_valid=nv, z_vs_sim=TT._rel(z[:nv], zs.float()[:nv]),
                                ssm_vs_sim=TT._rel(S, Ss), out_vs_ct=TT._rel(out.float()[:nv], ot[:nv]),
                                ssm_vs_ct=TT._rel(S, st), finite=bool(z.isfinite().all() and S.isfinite().all()))))
"""


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("T,nv,layer,rank", [(128, 100, 0, 0), (512, 300, 4, 7)])
def test_neff_compile_and_birsim(impl, T, nv, layer, rank, tmp_path):
    pytest.importorskip("neuronxcc")
    TT.checkpoint()
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    p = subprocess.run([sys.executable, "-c", _COMPILE, str(TT.ROOT), impl, str(T), str(nv), str(layer), str(rank)],
                       env=env, cwd=tmp_path, capture_output=True, text=True, timeout=3000)
    res = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")]
    assert p.returncode == 0 and res, p.stdout[-3000:] + p.stderr[-3000:]
    import json

    r = json.loads(res[0][len("RESULT "):])
    ok = (r["finite"] and r["z_vs_sim"] <= 1e-3 and r["ssm_vs_sim"] <= 1e-5 and r["out_vs_ct"] <= 1e-3
          and r["ssm_vs_ct"] <= 1e-5)
    TT._record(dict(kind="tkg2_neff_birsim", **r, ok=ok))
    assert ok, r


# --------------------------------------------------------------------------------------------- (d) trace-time rules


def _trace(impl, T=128):
    """Run the impl's kernel once under the simulator with nisa spied -> (dmas, dynamic, dma_transposes, matmuls,
    transposes, roundings)."""
    from merlin.serving.glm5_flash.neuron.ops import kda_prefill_nki as KN

    nisa = KN.nisa
    w = TT.synthetic_shard()
    x = (torch.randn(T, 4096, generator=torch.Generator().manual_seed(T)) * 0.5).to(torch.bfloat16)
    conv, ssm = TT.state(8, 2)
    nvt = torch.tensor([T - 28], dtype=torch.int64)
    yin, y, _ = K._in_conv(x, w, conv, nvt, K.NKI_BARRIERS)
    args = (K.prefill_kernel_args3(yin, conv, w, ssm, nvt) if impl in K.CONV_IN_KERNEL
            else K.prefill_kernel_args(y, yin, w, ssm, nvt))
    names = ("tensor_copy", "tensor_tensor", "tensor_scalar", "activation", "nc_matmul", "memset", "nc_transpose",
             "tensor_reduce", "tensor_tensor_scan", "iota", "affine_select", "scalar_tensor_tensor")
    real = {nm: getattr(nisa, nm) for nm in names + ("dma_copy", "dma_transpose")}
    rec = dict(dmas=[], dynamic=[], dma_transposes=[], matmuls=[], transposes=[], roundings=[])
    dt = lambda t: str(t.dtype).split(".")[-1]  # noqa: E731

    def spy_dma(*a, **kw):
        rest = {k: v for k, v in kw.items() if k not in ("dst", "src")}
        rec["dmas"].append(dict(dst=kw["dst"], src=kw["src"], kw=rest))
        return real["dma_copy"](*a, **kw)

    def make_spy(name):
        def spy(*a, **kw):
            if any(TT._dynamic(v) for v in list(a) + list(kw.values())):
                rec["dynamic"].append(name)
            if name == "nc_matmul":
                rec["matmuls"].append((dt(kw["stationary"]), dt(kw["moving"]), dt(kw["dst"])))
            if name == "nc_transpose":
                rec["transposes"].append((dt(kw["data"]), dt(kw["dst"])))
            dst = kw.get("dst")
            ins = [kw[k] for k in TT._TENSOR_ARGS if hasattr(kw.get(k), "dtype")]
            if dst is not None and dt(dst) == "bfloat16" and any(dt(t) == "float32" for t in ins):
                rec["roundings"].append((name, tuple(dst.shape)))
            return real[name](*a, **kw)
        return spy

    try:
        nisa.dma_copy = spy_dma
        nisa.dma_transpose = lambda *a, **kw: rec["dma_transposes"].append(1) or real["dma_transpose"](*a, **kw)
        for nm in names:
            setattr(nisa, nm, make_spy(nm))
        z, s = K.prefill_kernel(impl)(*args)
    finally:
        for nm, fn in real.items():
            setattr(nisa, nm, fn)
    assert bool(z.float().isfinite().all() and s.isfinite().all())
    return rec


@pytest.mark.parametrize("impl", IMPLS)
def test_trace_rules(impl):
    T, nprog, G = 128, 2, 4
    NCH = T // 64
    r = _trace(impl, T)
    assert not r["dynamic"] and not r["dma_transposes"] and r["dmas"], (r["dynamic"], r["dma_transposes"])
    for d in r["dmas"]:  # static dma_copy between HBM and SBUF, non-zero partition step on the HBM side
        assert not TT._dynamic(d["src"]) and not TT._dynamic(d["dst"])
        assert set(d["kw"]) <= {"dge_mode", "engine", "name"}, d["kw"]
        bufs = {TT._buf(d["src"]), TT._buf(d["dst"])}
        assert bufs & set(TT.HBM) and "sbuf" in bufs, bufs
        for t in (d["src"], d["dst"]):
            if TT._buf(t) in TT.HBM:
                assert [list(p) for p in t.get_pattern()][0][0] != 0
    # every matmul writes fp32 PSUM; fp32 operands pair with fp32 (TensorE rule); bf16 matmuls: per program 6 mask
    # builders (+1 for tkg2_bd's block-diagonal 0/1 mask) + per chunk G f_b products + 1 g_b product (N = G x 128)
    assert all(m[2] == "float32" for m in r["matmuls"])
    bf = [m for m in r["matmuls"] if m[0] == "bfloat16" or m[1] == "bfloat16"]
    assert all(m[:2] == ("bfloat16", "bfloat16") for m in bf)
    masks = 7 if (impl == "nki" and K.PREFILL_KERNEL == "kda_prefill_tkg2_bd") else 6
    assert len(bf) == nprog * (masks + NCH * (G + 1)), len(bf)
    bft = [t for t in r["transposes"] if t[0] == "bfloat16"]
    conv_tr = 3 * G if impl in K.CONV_IN_KERNEL else 0  # tkg3: the q | k | v conv windows (bit-exact)
    assert len(bft) == nprog * (2 * G + NCH * (2 + conv_tr)), len(bft)
    assert all(t[0] == t[1] for t in r["transposes"])
    # the only fp32 -> bf16 rounding: z, one VectorE multiply per chunk (on partitions 64-127)
    assert r["roundings"] == [("tensor_tensor", (64, G, 128))] * (nprog * NCH), r["roundings"]
    TT._record(dict(kind="tkg2_trace_rules", impl=impl, dmas=len(r["dmas"]), matmuls=len(r["matmuls"]),
                    transposes=len(r["transposes"]), ok=True))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))
