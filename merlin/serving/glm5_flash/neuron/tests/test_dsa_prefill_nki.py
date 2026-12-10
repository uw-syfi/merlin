"""CPU tests (no device) of the plan-6 NKI DSA prefill attention `ops/dsa_prefill_nki.dsa_prefill_attn` and its
production path (`dsa.dsa_forward` at T > 1, attn "auto" -> "nki_prefill"). The kernel runs through the production
`dsa._PREFILL_ATTN[2]` call (`wrap_nki` on the LNC2 grid) under the NKI CPU simulator (NKI_SIMULATOR=1); the compile
test runs neuronx-cc (NKI -> BIR -> NEFF for trn2, LNC2), BIRSim on the compiled program and the neuronx-cc perf-sim,
without executing anything on a device.

    python3 -m pytest -q glmflash/neuron/tests/test_dsa_prefill_nki.py      (from a /tmp working directory)

(a) synthetic: random q_lat / lat and token masks (30 % kept, causal, the row's own token always kept) at T 128-512, C
    512-2560, with and without the key-tile skipping (start_max = C - T / C - 1), rows whose first superblock (2048
    keys) is fully dropped (the online-softmax restart), one key per row, extreme logits: the output is within 4e-3 rel
    (max abs 1.5e-2) of the fp32 softmax reference, finite, and bitwise repeatable;
(b) real layer-3 shards (TP ranks 0 and 7): `dsa_forward` default (the kernel) against attn "dense" (the retained
    path) on identical inputs and caches, prefill chunks at every served form (start 0 / C - T with C < Cmax: key-tile
    skipping; C == Cmax with padded rows: no skipping), the selection bitwise equal (the same torch scores and
    `select_pools`), the caches bitwise equal, y within 1e-2 rel of the dense path (each ~4e-3 from fp32: bf16
    roundings) and no farther from the CPU fp32
    reference (dense masked attention in fp32 over the same selection) than the dense path is (x 1.25 + 1e-3);
(c) the NEFF compile + BIRSim at T 512 / C 2048 (output within 4e-3 of the fp32 reference) and the perf-sim span at the
    engine's T 4096 / C 8192 (start 4096) and C 4096 (start 0) chunks (recorded; guidance, not a gate);
(d) DMA forms (HANDOFF safeguard): every DMA is static (no scalar / vector runtime offset), no dma_transpose, no
    compute instruction at a runtime offset.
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

from merlin.serving.glm5_flash.neuron.ops import dsa  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops import dsa_prefill_nki as K  # noqa: E402

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(os.environ.get("GLM_DSA_PREFILL_ROWS", ROOT / "logs/dsa/prefill_nki.jsonl"))
MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")


def _record(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row, test="test_dsa_prefill_nki", kernel="dsa_prefill_attn")
    with OUT.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def _rel(a, b) -> float:
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def reference(q_lat, lat, bias):
    """fp32 softmax attention: q_lat [T, Hl, 512], lat [C, 512], bias [T, C] -> [T, Hl, 512] fp32."""
    lg = torch.einsum("thr,sr->ths", q_lat.float(), lat.float()) + bias.float()[:, None, :]
    return torch.einsum("ths,sr->thr", torch.softmax(lg, -1), lat.float())


def run_kernel(q_lat, lat, bias, start_max, vec_bias=None):
    """The production kernel call (wrap_nki on the LNC2 grid) under the simulator."""
    assert dsa._PREFILL_ATTN is not None
    vb = dsa.PREFILL_VEC_BIAS if vec_bias is None else vec_bias
    return dsa._PREFILL_ATTN[dsa.PREFILL_PROGS](q_lat.contiguous(), lat.t().contiguous(), lat.contiguous(),
                                                bias.contiguous(), start_max=start_max, vec_bias=vb)


def _synthetic(T, C, start, Hl=8, seed=0, kind="random", q_scale=0.05):
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(T, Hl, 512, generator=g) * q_scale).to(torch.bfloat16)
    lat = torch.randn(C, 512, generator=g).to(torch.bfloat16)
    pos = (start + torch.arange(T)).clamp(max=C - 1)
    s = torch.arange(C)
    causal = s[None] <= pos[:, None]
    if kind == "random":
        keep = (torch.rand(T, C, generator=g) < 0.3) & causal
    elif kind == "late":  # keys < 2048 dropped for every row that sees a later key (first superblock all dropped)
        keep = (torch.rand(T, C, generator=g) < 0.3) & causal & (s[None] >= 2048)
    elif kind == "one":  # only the row's own token
        keep = torch.zeros(T, C, dtype=torch.bool)
    else:
        raise ValueError(kind)
    keep |= s[None] == pos[:, None]
    bias = torch.where(keep, 0.0, dsa._NEG).to(torch.bfloat16)
    return q, lat, bias


# --------------------------------------------------------------------------------------------- (a) synthetic


@pytest.mark.parametrize("T,C,start,skip,kind", [
    (256, 1024, 768, True, "random"), (512, 2048, 1536, True, "random"), (384, 1536, 0, True, "random"),
    (256, 2560, 2304, True, "late"), (256, 2560, 2304, False, "late"), (128, 2560, 2432, False, "random"),
    (256, 1024, 768, True, "one"), (512, 512, 0, True, "random"),
])
@pytest.mark.parametrize("vec_bias", [0, 1])
def test_kernel_matches_fp32_reference(T, C, start, skip, kind, vec_bias):
    q, lat, bias = _synthetic(T, C, start, seed=T + C + start, kind=kind)
    sm = C - T if skip else C - 1
    assert start <= sm
    o = run_kernel(q, lat, bias, sm, vec_bias)
    ref = reference(q, lat, bias)
    assert o.shape == (T, 8, 512) and o.dtype == torch.bfloat16
    assert bool(o.float().isfinite().all())
    rel, mx = _rel(o.float(), ref), float((o.float() - ref).abs().max())
    o2 = run_kernel(q, lat, bias, sm, vec_bias)
    _record(dict(kind="synthetic", T=T, C=C, start=start, start_max=sm, mask=kind, vec_bias=vec_bias, rel=rel, max_abs=mx,
                 repeat_bitwise=bool(torch.equal(o.view(torch.int16), o2.view(torch.int16)))))
    assert rel <= 4e-3 and mx <= 1.5e-2, (rel, mx)
    assert torch.equal(o.view(torch.int16), o2.view(torch.int16))


def test_kernel_large_logits_and_skipping_bound():
    """Logits of +-80 (q scaled up), and the static key-tile bound: a row never reads past start_max + its block."""
    T, C, start = 256, 2048, 1792
    q, lat, bias = _synthetic(T, C, start, seed=5, q_scale=0.4)
    o = run_kernel(q, lat, bias, C - T)
    ref = reference(q, lat, bias)
    assert bool(o.float().isfinite().all()) and _rel(o.float(), ref) <= 4e-3
    assert K.block_tiles(4096, 8192, 4096) == [9] * 4 + [10] * 4 + [11] * 4 + [12] * 4 + [13] * 4 + [14] * 4 + \
        [15] * 4 + [16] * 4
    assert K.block_tiles(4096, 4096, 0) == [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4 + [5] * 4 + [6] * 4 + [7] * 4 + [8] * 4
    for tiles in (K.block_tiles(4096, 8192, 4096), K.block_tiles(4096, 4096, 0), K.block_tiles(4096, 9216, 9215)):
        a, b = K.split_blocks(tiles, 2)
        assert sorted(a + b) == list(range(32)) and sum(tiles[i] for i in a) == sum(tiles[i] for i in b)


# --------------------------------------------------------------------------------------------- (b) real weights


@pytest.fixture(scope="module", params=[0, 7])
def shard(request):
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    return request.param, dsa.shard_dsa(Checkpoint(MODEL_DIR), 3, request.param, 8)


def _i32(v):
    return torch.tensor(v, dtype=torch.int32)


def fp32_reference(x, w, cache, slots, start, n_valid, C, poolsel):
    """CPU fp32 DSA prefill step given the host caches before the step and a pool selection: y [B, T, 4096]."""
    from merlin.serving.glm5_flash.neuron.ops.common import Fp8W, lin

    f32 = torch.float32
    w32 = {k: (v if isinstance(v, Fp8W) else v.to(f32)) for k, v in w.items()}
    B, T, _ = x.shape
    cc = {k: cache[k].to(f32) for k in ("lat",)}
    q, latent, *_ = dsa.project(x.reshape(B * T, -1).to(f32), w32)
    dsa.cache_write(cc["lat"], slots, start, n_valid, latent.view(B, T, -1))
    pos = start[:, None] + torch.arange(T, dtype=torch.int32)[None, :]
    tmask = dsa.token_mask(poolsel, pos, C)
    o = dsa.mla_attention(q.view(B, T, -1, dsa.QK_DIM), w32, dsa.read_ctx(cc["lat"], slots, C), tmask)
    return lin(o.reshape(B * T, -1), w32["o"]).view(B, T, -1)


def _forward_both(w, T, C, start, n_valid, Cmax, seed):
    g = torch.Generator().manual_seed(seed)
    S = 3
    cache = dsa.new_cache(S, Cmax, pooled=True)
    for k in ("lat", "ik", "ig"):
        cache[k] = (torch.randn(cache[k].shape, generator=g) * (2.0 if k == "ig" else 1.0)).to(torch.bfloat16)
    cache["pk"] = torch.randn(cache["pk"].shape, generator=g) * 50.0
    h = torch.randn(1, T, dsa.HIDDEN, generator=g)
    x = (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
    slots, st, nv = _i32([2]), _i32([start]), _i32([n_valid])
    calls = []
    real = dsa._PREFILL_ATTN[dsa.PREFILL_PROGS]

    def spy(*a, **kw):
        calls.append(kw)
        return real(*a, **kw)

    outs = {}
    prev = dsa.use_prefill_kernel(spy)
    try:
        for attn in ("auto", "dense"):
            cc = {k: v.clone() for k, v in cache.items()}
            o = dsa.dsa_forward(x, w, cc["lat"], cc["ik"], cc["ig"], slots, st, nv, C, attn=attn, debug=True,
                                pk=cc["pk"], front="torch")  # the attention kernel on the torch selection
            outs[attn] = (o, cc)
    finally:
        dsa.use_prefill_kernel(prev)
    assert calls == [dict(start_max=dsa.prefill_start_max(T, C, Cmax))]  # the kernel ran once, in the default only
    return x, cache, slots, st, nv, outs


@pytest.mark.parametrize("T,C,start,n_valid,Cmax", [
    (512, 2048, 1536, 512, 2560),  # start = C - T below Cmax: key-tile skipping
    (512, 1024, 0, 512, 2560),  # a request's first chunk (<= 512 visible pools: every visible pool)
    (512, 2560, 2304, 200, 2560),  # C == Cmax, a chunk running past C with padded rows: no skipping
    (1024, 3072, 2048, 1024, 4096),  # > 512 visible pools on every row (exact top-512)
])
def test_real_weights_kernel_vs_dense(shard, T, C, start, n_valid, Cmax):
    rank, w = shard
    x, cache, slots, st, nv, outs = _forward_both(w, T, C, start, n_valid, Cmax, seed=100 + T + C + start)
    (on, cn), (od, cd) = outs["auto"], outs["dense"]
    assert torch.equal(on["poolsel"], od["poolsel"]) and torch.equal(on["scores"], od["scores"])
    for k in cn:  # slot 0 is scratch: padded rows write it at clamped (duplicate) positions, in any order
        assert torch.equal(cn[k][1:], cd[k][1:]), k
    pos = st[:, None] + torch.arange(T, dtype=torch.int32)[None, :]
    assert torch.equal(on["poolsel"], dsa.select_pools(on["scores"], pos))
    valid = torch.arange(T) < n_valid
    yn, yd = on["y"][0], od["y"][0]
    assert bool(yn.isfinite().all())
    ref = fp32_reference(x, w, cache, slots, st, nv, C, on["poolsel"])[0]
    r_nd = _rel(yn[valid], yd[valid])
    r_n, r_d = _rel(yn[valid], ref[valid]), _rel(yd[valid], ref[valid])
    nsel = on["poolsel"][0][valid].sum(-1)
    _record(dict(kind="real", rank=rank, T=T, C=C, start=start, n_valid=n_valid, cmax=Cmax,
                 start_max=dsa.prefill_start_max(T, C, Cmax), y_vs_dense=r_nd, y_vs_fp32=r_n, dense_vs_fp32=r_d,
                 max_sel=int(nsel.max()), min_sel=int(nsel.min())))
    assert r_nd <= 1e-2, r_nd
    assert r_n <= 1.25 * r_d + 1e-3, (r_n, r_d)


# --------------------------------------------------------------------------------------------- (c) NEFF + BIRSim

_COMPILE = r"""
import glob, json, os, sys, tempfile, numpy as np, torch, ml_dtypes
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.tests.test_dsa_prefill_nki import _synthetic, reference, _rel
T, C, start, sim, vb = (int(v) for v in sys.argv[2:7])
sm = C - T
q, lat, bias = _synthetic(T, C, start, seed=T + C)
art = tempfile.mkdtemp(prefix=f"pf_T{T}_C{C}_")
open(os.path.join(art, "pf_wrap.py"), "w").write(
    "from merlin.serving.glm5_flash.neuron.ops.dsa_prefill_nki import dsa_prefill_attn as F\n"
    f"def pf(q_lat, latT, lat, bias):\n    return F(q_lat, latT, lat, bias, start_max={sm}, vec_bias={vb})\n")
sys.path.insert(0, art)
import pf_wrap
tob = lambda t: t.float().numpy().astype(ml_dtypes.bfloat16)
ins = {"q_lat": tob(q), "latT": tob(lat.t().contiguous()), "lat": tob(lat), "bias": tob(bias)}
k = CompileKernel(func=pf_wrap.pf, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=bool(sim))
opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
               neuronx_cc_backend_opts=("--enable-perf-sim",))
nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                            enable_cache=False)
compiled = _compile_bir_to_neff(nir, opts, ins)  # neuronx-cc (+ BIRSim at the end of compilation); nothing executes
assert os.path.getsize(opts.output_path) > 0
res = dict(T=T, C=C, start=start, vec_bias=vb, neff_bytes=os.path.getsize(opts.output_path))
if sim:
    a = np.ascontiguousarray(np.asarray(compiled.birsim_outputs[0]))
    o = torch.from_numpy(np.frombuffer(a.tobytes(), dtype=np.int16).copy()).view(torch.bfloat16).view(T, -1, 512)
    ref = reference(q, lat, bias)
    res.update(rel=_rel(o.float(), ref), max_abs=float((o.float() - ref).abs().max()))
spans, engines = {}, {}
for f in sorted(glob.glob(os.path.join(art, "perf_sim.nc0*_sg00.sg0000.Block1.json"))):
    ev = json.load(open(f))["engine_events"]
    t0 = min(e["start_ts"] for v in ev.values() for e in v)
    t1 = max(e["start_ts"] + e["duration_ns"] for v in ev.values() for e in v)
    core = os.path.basename(f).split(".")[1].split("_")[0]
    spans[core] = round((t1 - t0) / 1e3, 2)
    engines[core] = {n: dict(n=len(l), busy_us=round(sum(e["duration_ns"] for e in l) / 1e3, 2)) for n, l in ev.items()}
res.update(perf_sim_span_us=spans, engines=engines.get("nc00"))
print("RESULT", json.dumps(res))
"""


def _compile(T, C, start, sim, tmp_path, vb=1):
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    return subprocess.Popen([sys.executable, "-c", _COMPILE, str(ROOT), str(T), str(C), str(start), str(sim), str(vb)],
                            env=env,
                            cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _result(proc):
    out, err = proc.communicate(timeout=3000)
    res = [ln for ln in out.splitlines() if ln.startswith("RESULT")]
    assert proc.returncode == 0 and res, out[-3000:] + err[-3000:]
    return json.loads(res[0][len("RESULT "):])


def test_neff_compile_birsim_and_perf_sim(tmp_path):
    """BIRSim at T 512 / C 2048 (start 1536) against the fp32 reference; the perf-sim span at the engine's chunks (T 4096
    at C 8192 / start 4096 and C 4096 / start 0), recorded (guidance, not a gate)."""
    pytest.importorskip("neuronxcc")
    procs = {(512, 2048, 1536, 1, vb): _compile(512, 2048, 1536, 1, tmp_path, vb) for vb in (0, 1)}
    procs.update({(4096, 8192, 4096, 0, vb): _compile(4096, 8192, 4096, 0, tmp_path, vb) for vb in (0, 1)})
    procs[(4096, 4096, 0, 0, 1)] = _compile(4096, 4096, 0, 0, tmp_path, 1)
    for (T, C, start, sim, vb), p in procs.items():
        r = _result(p)
        _record(dict(kind="neff", **r))
        if sim:
            assert r["rel"] <= 4e-3 and r["max_abs"] <= 1.5e-2, r


# --------------------------------------------------------------------------------------------- (d) DMA forms


def test_dmas_are_static():
    import nki.isa as nisa

    q, lat, bias = _synthetic(256, 1024, 768, seed=9)
    dmas, transposes, bad = [], [], []
    real = {"dma_copy": nisa.dma_copy, "dma_transpose": nisa.dma_transpose}
    names = ("tensor_copy", "tensor_scalar", "activation", "nc_matmul", "nc_transpose", "tensor_reduce",
             "scalar_tensor_tensor", "reciprocal", "memset", "affine_select")
    for nm in names:
        real[nm] = getattr(nisa, nm)

    def dyn(t):
        return getattr(t, "_scalar_offset", None) is not None or getattr(t, "_vector_offset", None) is not None

    def spy_dma(dst, src, *a, **kw):
        dmas.append(dyn(src) or dyn(dst))
        return real["dma_copy"](dst, src, *a, **kw)

    def make_spy(name):
        def spy(*a, **kw):
            if any(dyn(v) for v in list(a) + list(kw.values())):
                bad.append(name)
            return real[name](*a, **kw)
        return spy

    try:
        nisa.dma_copy = spy_dma
        nisa.dma_transpose = lambda *a, **kw: transposes.append(1) or real["dma_transpose"](*a, **kw)
        for nm in names:
            setattr(nisa, nm, make_spy(nm))
        run_kernel(q, lat, bias, 1024 - 256)
    finally:
        for nm, fn in real.items():
            setattr(nisa, nm, fn)
    assert dmas and not any(dmas) and not transposes and not bad, (sum(dmas), transposes, bad)


# --------------------------------------------------------------------------------------------- (e) the self-test


@pytest.fixture(scope="module")
def prefill_cases():
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    from merlin.serving.glm5_flash.neuron.tests.test_selftest_cpu import CpuEngine
    from merlin.serving.glm5_flash.service import selftest

    eng = CpuEngine(0)
    logs = []
    cs = selftest.device_cases(eng, 0, 32, logs.append, compile_fn=lambda f: f)
    return [c for c in cs if c.test in selftest.DSA_PREFILL_TESTS], logs


def test_selftest_dsa_prefill_cases(prefill_cases):
    """The plan-6 self-test (`selftest.dsa_prefill`, codes 69-71, after the MoE prefill tests) runs the production
    prefill path (the kernel under the simulator, once per case) and passes far below TOL; a kernel that ignores the
    selection (attends to every key of [:C]) or drops a head FAILs with code 69."""
    from merlin.serving.glm5_flash.service import selftest

    cs, logs = prefill_cases
    assert [c.name for c in cs] == ["dsa_prefill_c8192", "dsa_prefill_c9216_pad"]
    assert selftest.ALL_TESTS[-1] == "dsa_prefill" and selftest.exit_code("dsa_prefill", "fail") == 69
    assert selftest.describe(71) == "selftest dsa_prefill timeout"
    calls = []
    real = dsa._PREFILL_ATTN[dsa.PREFILL_PROGS]

    def spy(*a, **kw):
        calls.append(kw["start_max"])
        return real(*a, **kw)

    prev = dsa.use_prefill_kernel(spy)
    try:
        recs = selftest.run(cs, logs.append, exit=False)
    finally:
        dsa.use_prefill_kernel(prev)
    assert calls == [0, 9215]  # C - T at C 8192 (T = the 8192 chunk, i15 plan 41), C - 1 at C = cmax
    print(recs, [ln for ln in logs if "dsa_prefill" in ln])
    _record(dict(kind="selftest", recs=recs))
    assert all(r["ok"] and r["rel_err"] <= 1e-2 for r in recs), recs

    def no_mask(q_lat, latT, lat, bias, start_max):
        return real(q_lat, latT, lat, torch.zeros_like(bias), start_max=start_max)

    def drop_head(q_lat, latT, lat, bias, start_max):
        o = real(q_lat, latT, lat, bias, start_max=start_max)
        o[:, 3] = 0
        return o

    for fault in (no_mask, drop_head):
        prev = dsa.use_prefill_kernel(fault)
        try:
            with pytest.raises(selftest.SelfTestExit) as ex:
                selftest.run(cs[:1], logs.append, exit=False)
        finally:
            dsa.use_prefill_kernel(prev)
        assert ex.value.code == 69, fault.__name__


# --------------------------------------------------------------------------------------------- (f) the NKI selection


def _scores(T, P, seed, kind="random"):
    g = torch.Generator().manual_seed(seed)
    sc = (torch.relu(torch.randn(1, T, P, generator=g)) * 3 - 0.5).float()
    if kind == "ties":  # exact ties straddling the 512-th score, zeros, -0.0, negative-only rows, huge / tiny values
        kth = torch.sort(sc[0, 0, :P], descending=True).values[min(511, P - 1)]
        sc[0, :, 10:40] = kth
        sc[0, 3, :] = 0.0
        sc[0, 4, :] = -0.0
        sc[0, 5, ::2] = -0.0
        sc[0, 6, :] = -torch.rand(P, generator=g) - 0.1
        sc[0, 7, :] = torch.randn(P, generator=g) * 1e30
        sc[0, 8, :] = torch.randn(P, generator=g) * 1e-30
    return sc


@pytest.mark.parametrize("T,C,start,kind", [
    (256, 8192, 4096, "random"), (256, 8192, 4096, "ties"), (256, 2048, 0, "random"), (512, 9216, 8192, "ties"),
    (256, 4096, 1792, "ties"), (128, 4096, 3968, "random"),
])
def test_select_kernel_is_bitwise_torch(T, C, start, kind):
    """`prefill_select_bias` (the kernel under the simulator) == token_bias(select_pools(sc, pos), pos, C) bit for bit:
    ties at the 512-th score (lowest pool index first), +-0.0, negative k-th scores, huge / tiny magnitudes, rows with
    fewer / exactly / more than 512 visible pools, the open pool at every phase, rows past C."""
    sc = _scores(T, C // 4, seed=T + C + start, kind=kind)
    pos = (start + torch.arange(T, dtype=torch.int32))[None]
    b = dsa.prefill_select_bias(sc, pos, C)
    ref = dsa.token_bias(dsa.select_pools(sc, pos), pos, C)
    _record(dict(kind="select", T=T, C=C, start=start, scores=kind, ndiff=int((b != ref).sum())))
    assert b.dtype == torch.bfloat16 and torch.equal(b.view(torch.int16), ref.view(torch.int16))


_COMPILE_SEL = r"""
import glob, json, os, sys, tempfile, numpy as np, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops import dsa
from merlin.serving.glm5_flash.neuron.tests.test_dsa_prefill_nki import _scores
T, C, start, sim = (int(v) for v in sys.argv[2:6])
sc = _scores(T, C // 4, seed=T + C + start, kind="ties")
pos = (start + torch.arange(T, dtype=torch.int32))[None]
aux = dsa.prefill_select_aux(pos)
art = tempfile.mkdtemp(prefix=f"sel_T{T}_C{C}_")
open(os.path.join(art, "sel_wrap.py"), "w").write(
    "from merlin.serving.glm5_flash.neuron.ops.dsa_prefill_nki import dsa_prefill_select as F\n"
    f"def sel(sc, aux):\n    return F(sc, aux, n_ctx={C})\n")
sys.path.insert(0, art)
import sel_wrap
ins = {"sc": sc[0].numpy(), "aux": aux[0].numpy()}
k = CompileKernel(func=sel_wrap.sel, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=bool(sim))
opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
               neuronx_cc_backend_opts=("--enable-perf-sim",))
nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                            enable_cache=False)
compiled = _compile_bir_to_neff(nir, opts, ins)
res = dict(T=T, C=C, start=start)
if sim:
    a = np.ascontiguousarray(np.asarray(compiled.birsim_outputs[0]))
    b = torch.from_numpy(np.frombuffer(a.tobytes(), dtype=np.int16).copy()).view(T, C)
    ref = dsa.token_bias(dsa.select_pools(sc, pos), pos, C)[0].view(torch.int16)
    res.update(bitwise=bool(torch.equal(b, ref)), ndiff=int((b != ref).sum()))
spans = {}
for f in sorted(glob.glob(os.path.join(art, "perf_sim.nc0*_sg00.sg0000.Block1.json"))):
    ev = json.load(open(f))["engine_events"]
    t0 = min(e["start_ts"] for v in ev.values() for e in v)
    t1 = max(e["start_ts"] + e["duration_ns"] for v in ev.values() for e in v)
    spans[os.path.basename(f).split(".")[1].split("_")[0]] = round((t1 - t0) / 1e3, 2)
res.update(perf_sim_span_us=spans)
print("RESULT", json.dumps(res))
"""


def test_select_neff_birsim_and_perf_sim(tmp_path):
    """The selection kernel compiled by neuronx-cc and run by BIRSim (bitwise torch, with ties) at T 256 / C 8192 and
    the static P <= 512 path (C 2048); the perf-sim span at the engine's T 4096 / C 8192 (recorded)."""
    pytest.importorskip("neuronxcc")
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    procs = {a: subprocess.Popen([sys.executable, "-c", _COMPILE_SEL, str(ROOT), *map(str, a)], env=env, cwd=tmp_path,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for a in ((256, 8192, 4096, 1), (256, 2048, 0, 1), (4096, 8192, 4096, 0))}
    for a, p in procs.items():
        r = _result(p)
        _record(dict(kind="select_neff", **r))
        if a[3]:
            assert r["bitwise"], r


# --------------------------------------------------------------------------------------------- (g) iteration 2


@pytest.mark.parametrize("T,C,start", [(256, 2048, 1792), (512, 2560, 2048), (256, 1024, 0), (256, 2560, 2304)])
def test_pooled_kernel_is_bitwise_the_bias_kernel(T, C, start):
    """`dsa_prefill_attn_pooled` (the bias tile built in-kernel from the pool selection + aux) == `dsa_prefill_attn` on
    `token_bias` of the same selection, bit for bit (with and without key-tile skipping)."""
    sc = _scores(T, C // 4, seed=T + C + start, kind="ties")
    pos = (start + torch.arange(T, dtype=torch.int32))[None]
    sel = dsa.select_pools(sc, pos)
    g = torch.Generator().manual_seed(7)
    q = (torch.randn(T, 8, 512, generator=g) * 0.05).to(torch.bfloat16)
    lat = torch.randn(C, 512, generator=g).to(torch.bfloat16)
    for sm in {C - T, C - 1} if C - T >= start else {C - 1}:
        a = run_kernel(q, lat, dsa.token_bias(sel, pos, C)[0], sm, 1)
        b = dsa._PREFILL_ATTN_POOLED[dsa.PREFILL_PROGS](
            q, lat.t().contiguous(), lat, sel[0].to(torch.bfloat16).contiguous(),
            dsa.prefill_select_aux(pos)[0].contiguous(), start_max=sm, vec_bias=1)
        assert torch.equal(a.view(torch.int16), b.view(torch.int16)), sm


@pytest.mark.parametrize("T,C,start", [(256, 8192, 4096), (512, 9216, 8192), (256, 2048, 0), (1280, 8192, 3000)])
def test_select_pool_output_is_bitwise_select_pools(T, C, start):
    sc = _scores(T, C // 4, seed=T + C, kind="ties")
    pos = (start + torch.arange(T, dtype=torch.int32))[None]
    a = dsa.prefill_select_pools(sc, pos, C)
    assert a.dtype == torch.bfloat16 and torch.equal(a > 0, dsa.select_pools(sc, pos))


def test_dsa_forward_nki_selection_pooled_matches_torch_selection(shard):
    """Under attn "auto" with PREFILL_POOLED: the NKI selection (pool mask) and the torch selection give the same pool
    selection and bitwise the same y (the same scores in one CPU process)."""
    rank, w = shard
    T, C, start, Cmax = 512, 2048, 1536, 2560
    outs = {}
    prev, prev_front = dsa.PREFILL_SELECT, dsa.PREFILL_FRONT
    try:
        dsa.PREFILL_FRONT = "torch"  # the plan-6 selection paths behind the torch scores
        for sel in ("nki", "torch"):
            dsa.PREFILL_SELECT = sel
            g = torch.Generator().manual_seed(900)
            cache = dsa.new_cache(3, Cmax, pooled=True)
            for k in ("lat", "ik", "ig"):
                cache[k] = (torch.randn(cache[k].shape, generator=g)).to(torch.bfloat16)
            h = torch.randn(1, T, dsa.HIDDEN, generator=g)
            x = (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
            outs[sel] = dsa.dsa_forward(x, w, cache["lat"], cache["ik"], cache["ig"], _i32([2]), _i32([start]),
                                        _i32([T]), C, debug=True, pk=cache["pk"])
    finally:
        dsa.PREFILL_SELECT, dsa.PREFILL_FRONT = prev, prev_front
    assert torch.equal(outs["nki"]["poolsel"], outs["torch"]["poolsel"])
    assert torch.equal(outs["nki"]["y"], outs["torch"]["y"])


# --------------------------------------------------------------------------------------------- (h) plan 14: the front


def _front_inputs(T, P, seed, kind="random"):
    """q_idx [1, T, 32, 128] bf16, wts [1, T, 32] fp32, pk [1, P, 128] fp32. kind "ties": pooled keys repeated in runs
    (exactly equal scores straddling every row's 512-th), zero keys (scores +-0.0), rows with all-negative weights
    (scores <= 0), huge / tiny weights."""
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(1, T, 32, 128, generator=g) * 0.3).to(torch.bfloat16)
    wts = torch.randn(1, T, 32, generator=g) * 0.2
    pk = torch.randn(1, P, 128, generator=g)
    if kind == "ties":
        pk[0, 1::3] = pk[0, 0:P - 1:3][:pk[0, 1::3].shape[0]]  # pool 3i + 1 == pool 3i
        pk[0, 400:700] = pk[0, 399]  # a long run of equal pools (ties at the 512-th for many rows)
        pk[0, 5:9] = 0.0
        wts[0, 3] = -wts[0, 3].abs() - 0.01
        wts[0, 4] *= 1e20
        wts[0, 5] *= 1e-20
        wts[0, 6] = 0.0
    return q, wts, pk


@pytest.mark.parametrize("T,C,start,sm,kind", [
    (256, 4096, 1920, 1920, "random"),  # 480..544 visible pools: 511 / 512 / 513 rows, small and radix rows mixed
    (256, 4096, 1920, 1920, "ties"),
    (512, 2048, 0, 0, "random"),  # P <= 512: every block skips the scores (the visible pools)
    (1024, 8192, 1536, 1536, "ties"),  # small blocks (no scores) and radix blocks on the same program
    (256, 2560, 2400, 2559, "random"),  # C == Cmax: rows run past C (padded rows: every pool visible)
    (512, 4096, 0, 3584, "ties"),  # a loose start bound: radix blocks whose rows all keep every visible pool
    (512, 8192, 4096, 4096, "ties"),  # the engine's tail chunk form (start = C - T), every row > 512 pools
    (1024, 8192, 3800, 3800, "random"),  # radix groups whose blocks have different caps (zeros above the smaller)
])
def test_front_selection_exact_on_own_scores(T, C, start, sm, kind):
    """`dsa.prefill_front` (the kernel under the simulator, production `wrap_nki` call): the mask is bitwise
    `select_pools` of the kernel's own scores (debug), the debug and production masks are bitwise equal, the scores are
    the torch fp32 `scores` up to the head-sum order (visible pools), and the mask is 0 on every invisible pool."""
    P = C // 4
    q, wts, pk = _front_inputs(T, P, seed=T + C + start, kind=kind)
    pos = (start + torch.arange(T, dtype=torch.int32))[None]
    sel, sc = dsa.prefill_front(q, wts, pk, pos, C, sm, debug=True)
    sel0, none = dsa.prefill_front(q, wts, pk, pos, C, sm, debug=False)
    assert none is None and sel.dtype == torch.bfloat16 and sel.shape == (1, T, P) and sc.dtype == torch.float32
    ref = dsa.scores(q, wts, pk)
    vis = torch.arange(P)[None, None] < ((pos + 1) // dsa.KPOOL)[..., None]
    rel = _rel(sc[vis], ref[vis])
    own = dsa.select_pools(sc, pos)
    n_torch = int(((sel > 0) != dsa.select_pools(ref, pos)).sum())
    _record(dict(kind="front", T=T, C=C, start=start, start_max=sm, scores=kind, scores_rel=rel,
                 ndiff_own=int(((sel > 0) != own).sum()), ndiff_vs_torch_selection=n_torch,
                 min_sel=int((sel > 0).sum(-1).min()), max_sel=int((sel > 0).sum(-1).max())))
    assert torch.equal(sel > 0, own) and bool(((sel == 0) | (sel == 1)).all())
    assert torch.equal(sel0.view(torch.int16), sel.view(torch.int16))
    assert not bool((sel > 0)[~vis].any())
    assert rel <= 3e-7, rel


def test_front_caps_and_split():
    """The static per-block cap / skip bounds and the deal of the blocks at the engine's chunks."""
    caps = K.front_caps(4096, 2048, 4096)  # C 8192, start 4096: 1056..2048 visible pools
    assert [c for c, _ in caps] == [min(2048, -(-(1024 + 32 * (b + 1)) // 128) * 128) for b in range(32)]
    assert not any(s for _, s in caps)
    caps = K.front_caps(4096, 1024, 0)  # C 4096, start 0: blocks 0-15 see <= 512 pools
    assert [s for _, s in caps] == [True] * 16 + [False] * 16
    assert [c for c, _ in caps][15:17] == [512, 640]
    for T, P, sm in ((4096, 2048, 4096), (4096, 1024, 0), (4096, 2304, 9215)):
        a, b = K.front_split(T, P, sm, 2)
        assert sorted(a + b) == list(range(T // 128))
    assert K.front_caps(4096, 2304, 9215) == [(2304, False)] * 32


@pytest.mark.parametrize("Cmax,C,start,n_valid", [(4096, 2048, 1536, 512), (2560, 2560, 2304, 200),
                                                  (2560, 1024, 0, 512)])
def test_dsa_forward_front_vs_retained(shard, Cmax, C, start, n_valid):
    """`dsa_forward` default (the fused front) vs front="torch" (the retained scores + select_pools) on real layer-3
    shards: the default's selection is exact on its own scores, its scores within 3e-7 of the retained ones (visible
    pools), the caches bitwise equal, y within 1e-2 of the retained path and no farther from the CPU fp32 reference;
    the front kernel ran once, at the engine's start bound."""
    rank, w = shard
    T = 512
    g = torch.Generator().manual_seed(300 + C + start)
    cache = dsa.new_cache(3, Cmax, pooled=True)
    for k in ("lat", "ik", "ig"):
        cache[k] = (torch.randn(cache[k].shape, generator=g) * (2.0 if k == "ig" else 1.0)).to(torch.bfloat16)
    cache["pk"] = torch.randn(cache["pk"].shape, generator=g) * 50.0
    h = torch.randn(1, T, dsa.HIDDEN, generator=g)
    x = (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
    slots, st, nv = _i32([2]), _i32([start]), _i32([n_valid])
    calls = []
    real = dsa._PREFILL_FRONT[dsa.PREFILL_PROGS]

    def spy(*a, **kw):
        calls.append(kw)
        return real(*a, **kw)

    outs = {}
    prev = dsa.use_prefill_front(spy)
    try:
        for front in ("auto", "torch"):
            cc = {k: v.clone() for k, v in cache.items()}
            outs[front] = (dsa.dsa_forward(x, w, cc["lat"], cc["ik"], cc["ig"], slots, st, nv, C, debug=True,
                                           pk=cc["pk"], front=front), cc)
    finally:
        dsa.use_prefill_front(prev)
    assert calls == [dict(n_ctx=C, start_max=dsa.prefill_start_max(T, C, Cmax), debug=1)]
    (on, cn), (ot, ct) = outs["auto"], outs["torch"]
    for k in cn:
        assert torch.equal(cn[k][1:], ct[k][1:]), k
    pos = st[:, None] + torch.arange(T, dtype=torch.int32)[None, :]
    valid = torch.arange(T) < n_valid
    assert torch.equal(on["poolsel"][:, valid], dsa.select_pools(on["scores"], pos)[:, valid])
    P = C // 4
    vis = (torch.arange(P)[None, None] < ((pos + 1) // dsa.KPOOL)[..., None]) & valid[None, :, None]
    r_sc = _rel(on["scores"][vis], ot["scores"][vis])
    ref = fp32_reference(x, w, cache, slots, st, nv, C, on["poolsel"])[0]
    yn, yt = on["y"][0], ot["y"][0]
    r_nt, r_n, r_t = _rel(yn[valid], yt[valid]), _rel(yn[valid], ref[valid]), _rel(yt[valid], ref[valid])
    nsel_diff = int((on["poolsel"][:, valid] != ot["poolsel"][:, valid]).sum())
    _record(dict(kind="front_real", rank=rank, T=T, C=C, start=start, n_valid=n_valid, cmax=Cmax, scores_rel=r_sc,
                 sel_ndiff_vs_retained=nsel_diff, y_vs_retained=r_nt, y_vs_fp32=r_n, retained_vs_fp32=r_t))
    assert bool(yn.isfinite().all()) and r_sc <= 3e-7
    assert r_nt <= 1e-2 and r_n <= 1.25 * r_t + 1e-3, (r_nt, r_n, r_t)


def test_front_vec_accumulation_matches_pe():
    """FRONT_ACC "vec" (torch's VectorE op order) and the default "pe" (TensorE diag(wf) products, PSUM head sum): both
    exact on their own scores, scores within fp32 rounding of each other and of torch."""
    T, C, start = 512, 8192, 3900
    P = C // 4
    q, wts, pk = _front_inputs(T, P, seed=11, kind="ties")
    pos = (start + torch.arange(T, dtype=torch.int32))[None]
    qf, wf = dsa.score_operands(q, wts, 0, T)
    aux = dsa.prefill_select_aux(pos)[0].contiguous()
    ref = dsa.scores(q, wts, pk)[0]
    vis = torch.arange(P)[None] < ((pos[0] + 1) // dsa.KPOOL)[:, None]
    for acc in ("vec", "pe"):
        sel, sc = dsa._PREFILL_FRONT[dsa.PREFILL_PROGS](qf[0].contiguous(), wf[0].contiguous(), pk[0].contiguous(),
                                                        aux, n_ctx=C, start_max=start, debug=1, acc=acc)
        assert torch.equal(sel > 0, dsa.select_pools(sc[None], pos)[0]), acc
        assert _rel(sc[vis], ref[vis]) <= 3e-7, acc


# ----------------------------------------------------------------------------------- (i) plan 17: the TP row split


def test_split_rows_and_caps():
    """`split_rows` deals interleaved 128-row blocks (every row once, ascending per rank); the split kernel's per-slot
    bounds are the worst rank's (`front_caps(..., slot_stride)` = the unsplit caps of block k * tp + tp - 1), so they
    are rank-invariant and never below a rank's own block's cap; a slot is "small" only if every rank's block is."""
    for T, tp in ((4096, 8), (1024, 8), (512, 4)):
        rows = [dsa.split_rows(T, tp, r) for r in range(tp)]
        assert sorted(sum(rows, [])) == list(range(T))
        assert all(r == sorted(r) and len(r) == T // tp for r in rows)
        assert rows[3][:2] == [3 * 128, 3 * 128 + 1]
        assert T // tp == 128 or rows[3][128] == (tp + 3) * 128
    assert not dsa.split_ok(2048 + 128, 8) and dsa.split_ok(4096, 8) and not dsa.split_ok(4096, 1)
    for T, P, sm in ((4096, 2048, 4096), (4096, 1024, 0), (4096, 2304, 9215), (1024, 1024, 1536)):
        full = K.front_caps(T, P, sm)
        for tp in (8, 4):
            sl = K.front_caps(T // tp, P, sm, tp)
            assert sl == [full[k * tp + tp - 1] for k in range(T // (128 * tp))]
            for k, (cap, small) in enumerate(sl):
                for r in range(tp):
                    c_r, s_r = full[k * tp + r]
                    assert c_r <= cap and (s_r or not small)
    assert K.front_caps(4096, 2048, 4096, 1) == K.front_caps(4096, 2048, 4096)


def _emulate_split(q, wts, pk, pos, C, sm, tp, debug, u8=1):
    """Every TP rank's `prefill_front_split` on the CPU simulator with an emulated all-gather: pass 1 records each
    rank's gather payloads (the outputs are discarded), pass 2 reruns each rank with the gathers answered by the
    concatenation of every rank's payloads (rank order). Returns per rank (sel, scores)."""
    T = q.shape[1]
    prev = dsa.PREFILL_SPLIT_U8
    dsa.PREFILL_SPLIT_U8 = u8
    try:
        own = [torch.tensor(dsa.split_rows(T, tp, r), dtype=torch.long) for r in range(tp)]
        payloads = [[] for _ in range(tp)]

        def run(r, gather):
            return dsa.prefill_front_split(q[:, own[r]], wts[:, own[r]], pk, pos[:, own[r]], C, sm, T, gather, debug)

        for r in range(tp):
            def rec(t, r=r):
                payloads[r].append(t.clone())
                return torch.cat([t] * tp)
            run(r, rec)
        outs = []
        for r in range(tp):
            i = iter(range(len(payloads[r])))

            def gat(t, r=r):
                j = next(i)
                assert torch.equal(t.view(torch.uint8), payloads[r][j].view(torch.uint8))  # deterministic
                return torch.cat([payloads[s][j] for s in range(tp)])
            outs.append(run(r, gat))
        return outs
    finally:
        dsa.PREFILL_SPLIT_U8 = prev


@pytest.mark.parametrize("T,C,start,sm,kind,tp", [
    (1024, 8192, 7168, 7168, "ties", 8),  # the engine's tail chunk form (start = C - T)
    (1024, 4096, 0, 3072, "random", 8),  # chunk 0: small slots and radix slots
    (1024, 4096, 1536, 1536, "ties", 8),  # 512-th pool straddled inside the chunk (small / radix rows mixed)
    (1024, 9216, 8192, 9215, "random", 8),  # C == Cmax: padded rows past C (no skipping)
    (512, 8192, 3800, 3800, "random", 4),
])
def test_split_front_is_bitwise_unsplit(T, C, start, sm, kind, tp):
    """The 8-rank (emulated) split front gathers to the unsplit `prefill_front` mask bit for bit (debug and production
    kernels, uint8 and bf16 payloads), on every rank; the debug scores too (visible pools)."""
    P = C // 4
    q, wts, pk = _front_inputs(T, P, seed=T + C + start + 17, kind=kind)
    pos = (start + torch.arange(T, dtype=torch.int32))[None]
    ref_sel, ref_sc = dsa.prefill_front(q, wts, pk, pos, C, sm, debug=True)
    ref0, _ = dsa.prefill_front(q, wts, pk, pos, C, sm, debug=False)
    assert torch.equal(ref0.view(torch.int16), ref_sel.view(torch.int16))
    for debug, u8 in ((True, 1), (False, 1), (False, 0)):
        outs = _emulate_split(q, wts, pk, pos, C, sm, tp, debug, u8)
        for r, (sel, sc) in enumerate(outs):
            assert sel.dtype == torch.bfloat16 and sel.shape == (1, T, P)
            assert torch.equal(sel.view(torch.int16), ref_sel.view(torch.int16)), (debug, u8, r)
            if debug:  # visible pools bitwise (above a block's own cap the split kernel may score what the unsplit
                #   one writes as 0: invisible to the rows either way)
                vis = torch.arange(P)[None, None] < ((pos + 1) // dsa.KPOOL)[..., None]
                assert torch.equal(sc[vis].view(torch.int32), ref_sc[vis].view(torch.int32)), r
    _record(dict(kind="split_front", T=T, C=C, start=start, start_max=sm, tp=tp, scores=kind, bitwise=True))


@pytest.mark.parametrize("arm", ["A", "AB"])
def test_dsa_forward_split_emulated(shard, arm):
    """`dsa_forward` with own_rows / mask_gather (the engine's prefill region) on every one of the 8 TP ranks (real
    layer-3 shard of the fixture's rank, the indexer replicated) with an emulated all-gather: arm "A" gives the
    unsplit forward's y, mask and scores bit for bit; arm "AB" (idx_wq on the own rows) a mask exact on its own
    scores, scores within bf16 q_idx rounding of the unsplit ones (a 128-row GEMM); the caches bitwise in both."""
    _, w = shard
    T, tp, Cmax, C, start, n_valid = 1024, 8, 4096, 4096, 3072, 1000
    g = torch.Generator().manual_seed(1717)
    cache = dsa.new_cache(3, Cmax, pooled=True)
    for k in ("lat", "ik", "ig"):
        cache[k] = (torch.randn(cache[k].shape, generator=g) * (2.0 if k == "ig" else 1.0)).to(torch.bfloat16)
    cache["pk"] = torch.randn(cache["pk"].shape, generator=g) * 50.0
    h = torch.randn(1, T, dsa.HIDDEN, generator=g)
    x = (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
    slots, st, nv = _i32([2]), _i32([start]), _i32([n_valid])

    def fwd(own=None, gather=None):
        cc = {k: v.clone() for k, v in cache.items()}
        o = dsa.dsa_forward(x, w, cc["lat"], cc["ik"], cc["ig"], slots, st, nv, C, debug=True, pk=cc["pk"],
                            own_rows=own, mask_gather=gather)
        return o, cc

    prev = dsa.PREFILL_FRONT_SPLIT, dsa.PREFILL_SPLIT_ARM
    dsa.PREFILL_FRONT_SPLIT, dsa.PREFILL_SPLIT_ARM = True, arm
    try:
        ref, rc = fwd()  # no own_rows: the unsplit (plan 14) path
        own = [_i32(dsa.split_rows(T, tp, r)) for r in range(tp)]
        pay = [[] for _ in range(tp)]
        for r in range(tp):
            fwd(own[r], lambda t, r=r: (pay[r].append(t.clone()), torch.cat([t] * tp))[1])
        pos = st[:, None] + torch.arange(T, dtype=torch.int32)[None, :]
        for r in (0, 3, 7):
            cnt = [0]

            def gat(t, r=r, cnt=cnt):
                j = cnt[0]
                cnt[0] += 1
                assert torch.equal(t.view(torch.uint8), pay[r][j].view(torch.uint8))
                return torch.cat([pay[s][j] for s in range(tp)])
            o, cc = fwd(own[r], gat)
            for k in cc:
                assert torch.equal(cc[k], rc[k]), k
            vis = (torch.arange(C // 4)[None, None] < ((pos + 1) // 4)[..., None])
            if arm == "A":
                assert torch.equal(o["poolsel"], ref["poolsel"]) and torch.equal(o["scores"][vis], ref["scores"][vis])
                assert torch.equal(o["y"], ref["y"])
            else:
                valid = torch.arange(T) < n_valid
                assert torch.equal(o["poolsel"][:, valid], dsa.select_pools(o["scores"], pos)[:, valid])
                vis = vis & valid[None, :, None]
                r_sc = _rel(o["scores"][vis], ref["scores"][vis])  # q_idx from a 128-row GEMM: bf16 rounding of
                #   q_idx may differ from the T-row GEMM's (CPU: 4e-5); the contract is exactness on its own scores
                _record(dict(kind="split_forward_AB", rank=r, scores_rel_vs_unsplit=r_sc,
                             sel_rows_diff=int((o["poolsel"] != ref["poolsel"])[:, valid].any(-1).sum())))
                assert r_sc <= 1e-3, r_sc
    finally:
        dsa.PREFILL_FRONT_SPLIT, dsa.PREFILL_SPLIT_ARM = prev


def test_selftest_dsa_region_split_call(shard):
    """The self-test's `dsa_prefill` region (`selftest._dsa_region` bound as the case binds it: C and mask_gather by
    keyword, own_rows by keyword) on 8 emulated TP ranks returns the unsplit region's y / scores / mask (arm AB:
    scores within q_idx rounding, the mask exact on its own scores)."""
    import functools

    from merlin.serving.glm5_flash.service import selftest

    _, w = shard
    T, tp, Cmax, C, start, n_valid = 1024, 8, 4096, 4096, 3072, 1024
    x, c, slots, st, nv = selftest.dsa_prefill_inputs(T, 3, Cmax, start, n_valid, 77)
    pos = st[:, None] + torch.arange(T, dtype=torch.int32)[None, :]

    def call(own, gather):
        cc = {k: v.clone() for k, v in c.items()}
        f = functools.partial(selftest._dsa_region, C=C, mask_gather=gather)
        return f(x, w, cc["lat"], cc["ik"], cc["ig"], cc["pk"], slots, st, nv, own_rows=own)

    y0, sc0, sel0 = call(None, None)
    own = [_i32(dsa.split_rows(T, tp, r)) for r in range(tp)]
    pay = [[] for _ in range(tp)]
    for r in range(tp):
        call(own[r], lambda t, r=r: (pay[r].append(t.clone()), torch.cat([t] * tp))[1])
    cnt = [0]

    def gat(t):
        j = cnt[0]
        cnt[0] += 1
        return torch.cat([pay[s][j] for s in range(tp)])
    y, sc, sel = call(own[5], gat)
    vis = torch.arange(C // 4)[None, None] < ((pos + 1) // 4)[..., None]
    assert torch.equal(dsa.select_pools(sc.float(), pos), sel > 0)
    assert _rel(sc[vis], sc0[vis]) <= 1e-3 and _rel(y.float(), y0.float()) <= 1e-2
    _record(dict(kind="selftest_region_split", sel_rows_diff=int((sel != sel0).any(-1).sum()),
                 scores_rel=_rel(sc[vis], sc0[vis]), y_rel=_rel(y.float(), y0.float())))
