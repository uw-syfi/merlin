"""Tests of the latency layout's decode mHC kernels (`ops/mhc_l64_nki.py`), NKI simulator and BIRSim (no device). The
simulator's communicator is a 1-rank world (`GATHER_WORLD` 1: the all-reduce returns the partial) unless a test
simulates several ranks.

  entry      hc_pre_norm20z: h and pre | post bitwise fused20's `hc_pre_norm20_tkg`; coefz replicated
  block end  gpost20 bitwise fused20's `hc_post20_tkg` on fused20's coefficients (N 1-4, 8): the deferred Sinkhorn
             (replicated at N 1 / 8, spread at N 2-4), the column-block-major all-reduce buffer at N > 1, the post-mix
  boundary   gpost_pre_norm20z: the new streams bitwise fused20's `hc_post_pre_norm20_tkg`; against the fp32 reference
             (`reference.ops`) on those streams, over seeds: the comb logits within 1e-5, pre / post no farther than
             fused20's, h's error within 2% of fused20's
  r          the Gram-form r against the fp64 RMS of the fp32 collapsed row: <= 1e-6, <= 1e-4 when the streams cancel in
             the collapse down to |col| / |x| ~ 3e-2
  ranks      4 simulated ranks: gsum of exactly representable partials is the exact sum of each group of n ranks (n 1,
             2, 4; N 1 and 4) on every rank; the boundary kernel on per-rank partials equals the 1-rank kernel on their
             sum, every rank bitwise equal
  names      per-n kernels have distinct NKI cache keys; the collective detector flags them and not other kernels
  BIRSim     neuronx-cc + BIRSim at N 1 and 4: the bitwise properties against fused20's kernels (under BIRSim), the
             boundary's coefficients and h against the fp32 reference on BIRSim's own streams; every all-reduce kernel
             compiles to a NEFF at world 64 (n 32 / 64, N 1 / 4)

    python3 -m pytest -q -p no:cacheprovider merlin/serving/glm5_flash/neuron/tests/test_mhc_l64_nki.py
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

nki = pytest.importorskip("nki")
pytest.importorskip("libtorch_neuronx_lite")

import nki.isa as nisa  # noqa: E402
import nki.language as nl  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import mhc  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops import mhc_l64_nki as ML  # noqa: E402
from merlin.serving.glm5_flash.reference import ops as R  # noqa: E402

MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
D = 4096


@pytest.fixture(autouse=True)
def _world1(monkeypatch):
    monkeypatch.setattr(ML, "GATHER_WORLD", 1)


def bits(a, b) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    v = torch.int16 if a.element_size() == 2 else torch.int32
    return bool(torch.equal(a.contiguous().view(v), b.contiguous().view(v)))


def wset(g):
    fn = (torch.randn(24, 4 * D, generator=g) * 0.02).to(torch.bfloat16)
    w = dict(fn=fn, base=torch.randn(24, generator=g) * 0.5, scale=torch.rand(3, generator=g) + 0.5)
    w.update(mhc.kernel_layout(w["fn"], w["base"], w["scale"]))
    return w


def streams_like(N: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(N, 1, D, generator=g)
    s = base * torch.tensor([1.0, 0.7, -0.4, 1.3]).view(1, 4, 1) + 0.1 * torch.randn(N, 4, D, generator=g)
    return s.to(torch.bfloat16)


def part_like(N: int, seed: int):
    return 0.3 * torch.randn(N, D, generator=torch.Generator().manual_seed(seed))


@pytest.fixture(scope="module")
def weight_sets():
    """[(name, w_a, nw_a, w_b, nw_b)]: synthetic, plus layers 3 / 44 (attn -> ffn) when the checkpoint is mounted."""
    g = torch.Generator().manual_seed(7)
    out = [("synthetic", wset(g), (torch.rand(D, generator=g) * 2).to(torch.bfloat16), wset(g),
            (torch.rand(D, generator=g) * 2).to(torch.bfloat16))]
    if Path(MODEL_DIR, "config.json").exists():
        from merlin.serving.glm5_flash.reference.config import TextConfig
        from merlin.serving.glm5_flash.reference.weights import Checkpoint

        ck = Checkpoint(TextConfig.from_model_dir(MODEL_DIR).model_dir)
        for L in (3, 44):
            w = mhc.shard_hc(ck, L)
            out.append((f"layer{L}", w["attn"], w["in_norm"], w["ffn"], w["post_norm"]))
    return out


# ----------------------------------------------------------------------------------------------- NKI simulator
@pytest.mark.parametrize("N", [1, 2, 4])
def test_entry_matches_fused20(weight_sets, N):
    for name, wa, nwa, _, _ in weight_sets:
        s = streams_like(N, 100 + N)
        h0, c0 = mhc.hc_pre_norm20_fused(s, wa, nwa)
        h1, z1 = ML.pre_norm_z(s, wa, nwa)
        assert bits(h0, h1) and bits(c0[:, :, :8], z1[:, :, :8]), name
        assert bits(z1, z1[0:1].expand_as(z1)) and not bits(c0, z1), name  # replicated; comb columns: the raw logits


@pytest.mark.parametrize("N", [1, 2, 3, 4, 8])
def test_block_end_bitwise_fused20(weight_sets, N):
    for name, wa, nwa, _, _ in weight_sets:
        s = streams_like(N, 200 + N)
        y = part_like(N, 201 + N)
        _, c0 = mhc.hc_pre_norm20_fused(s, wa, nwa)
        _, z0 = ML.pre_norm_z(s, wa, nwa)
        assert bits(ML.gpost(y, s, z0, 64), mhc.hc_post20_fused(y, s, c0)), name
        assert bits(ML.gsum(y, 64), y), name


@pytest.mark.parametrize("N", [1, 2, 4, 8])
def test_boundary_streams_bitwise_fused20(weight_sets, N):
    for name, wa, nwa, wb, nwb in weight_sets:
        s = streams_like(N, 300 + N)
        y = part_like(N, 301 + N)
        _, c0 = mhc.hc_pre_norm20_fused(s, wa, nwa)
        _, z0 = ML.pre_norm_z(s, wa, nwa)
        s0, _, _ = mhc.hc_post_pre_norm20_fused(y, s, c0, wb, nwb)
        s1, h1, z1 = ML.gpost_pre_norm_z(y, s, z0, wb, nwb, 32)
        assert bits(s0, s1), name
        assert h1.shape == (N, D) and z1.shape == (128, N, 24) and bits(z1, z1[0:1].expand_as(z1)), name


def reference(x, w, nw):
    """The fp32 reference (`reference.ops`) of the next block's hc_pre_norm on the streams x [N, 4, D] -> (pre, post,
    z = mix * scale + base [N, 24], h)."""
    N = x.shape[0]
    flat = R.unweighted_rms_norm(x.reshape(N, -1), 1e-5)
    sc = torch.cat([w["scale"][0].expand(4), w["scale"][1].expand(4), w["scale"][2].expand(16)]).float()
    z = torch.nn.functional.linear(flat, w["fn"].float()) * sc + w["base"].float()
    pre, post, _ = R.hc_weights(x, w["fn"].float(), w["base"], w["scale"], eps_norm=1e-5, hc_eps=1e-6, iters=20)
    return pre, post, z, R.rms_norm(R.hc_collapse(x, pre), nw.float(), 1e-5)


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


SEEDS = tuple(range(24))  # h's error is bf16 rounding noise: its sums need many seeds


@pytest.mark.parametrize("N", [1, 4])
def test_boundary_vs_fp32_reference(weight_sets, N):
    """The boundary kernel's h and coefficients against the fp32 reference on its own new streams (bitwise fused20's),
    norm relative errors summed over seeds, next to fused20's boundary kernel on the same inputs: the comb logits within
    1e-5 per seed (fused20: ~1e-3 from the bf16 rounding of the normalized streams), pre / post no farther than
    fused20's, h within 2% of fused20's (both are bf16 rounding noise around ~3e-3)."""
    for name, wa, nwa, wb, nwb in weight_sets:
        tot = dict(z=0.0, pre=0.0, post=0.0, h=0.0, pre0=0.0, post0=0.0, h0=0.0)
        for sd in SEEDS:
            s = streams_like(N, 1300 + sd)
            y = part_like(N, 1400 + sd)
            _, c0 = mhc.hc_pre_norm20_fused(s, wa, nwa)
            _, z0 = ML.pre_norm_z(s, wa, nwa)
            s0, h0, cc0 = mhc.hc_post_pre_norm20_fused(y, s, c0, wb, nwb)
            s1, h1, z1 = ML.gpost_pre_norm_z(y, s, z0, wb, nwb, 32)
            assert bits(s0, s1), (name, sd)
            pre_r, post_r, z_r, h_r = reference(s1.float(), wb, nwb)
            c1, k0 = z1[0].float(), cc0[0].float()
            tot["z"] += rel(c1[:, 8:], z_r[:, 8:])
            tot["pre"] += rel(c1[:, 0:4], pre_r)
            tot["post"] += rel(c1[:, 4:8], post_r)
            tot["h"] += rel(h1.float(), h_r)
            tot["pre0"] += rel(k0[:, 0:4], pre_r)
            tot["post0"] += rel(k0[:, 4:8], post_r)
            tot["h0"] += rel(h0.float(), h_r)
        row = dict(weights=name, N=N, **tot)
        assert tot["z"] <= 1e-5 * len(SEEDS), row
        assert tot["pre"] <= tot["pre0"] and tot["post"] <= tot["post0"], row
        assert tot["h"] <= 1.02 * tot["h0"], row


def gram_r_tkg(streams, cfz, nw):
    """The block norm's r alone (`_gram` + `_collapse_norm_gram`) on streams [1, 4, D] bf16 with pre in cfz[:, 0, 0:4]
    -> r [128, 1] fp32 (replicated)."""
    N, H4, Dn = streams.shape
    Q = Dn // 128
    r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    xs = nl.ndarray((128, N, H4, Q), dtype=streams.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[Q, 128], [H4 * Dn, N], [Dn, H4], [1, Q]], offset=0))
    cf = ML._load_coefz(cfz, N)
    nwt = nl.ndarray((128, Q), dtype=nw.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=nwt, src=nw.ap(pattern=[[Q, 128], [1, Q]], offset=0))
    ones = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    gs = ML._gram(xs, ones, Q)
    _, rs = ML._collapse_norm_gram(xs, cf, gs, nwt, Q, Dn)
    nisa.dma_copy(dst=r, src=rs)
    return r


@pytest.mark.parametrize("cancel", [None, 1e-1, 3e-2])
def test_gram_norm_r_error(cancel):
    """r = rsqrt(pre^T G pre / D + eps) vs the fp64 RMS of the fp32 collapsed row; cancel: x_3 chosen so that col =
    sum_j pre_j x_j ~ cancel * |x| (the quadratic form's fp32 cancellation grows ~ (|x| / |col|)^2 2^-24)."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    k = wrap_nki(nki.jit(gram_r_tkg))
    for sd in range(4):
        g = torch.Generator().manual_seed(500 + sd)
        pre = torch.rand(4, generator=g) * 0.9 + 0.05
        x = torch.randn(4, D, generator=g) * torch.tensor([1.0, 0.7, 0.4, 1.3]).view(4, 1)
        if cancel is not None:
            rr = torch.randn(D, generator=g) * cancel * x.norm() / D ** 0.5
            x[3] = (rr - pre[0] * x[0] - pre[1] * x[1] - pre[2] * x[2]) / pre[3]
        xb = x.to(torch.bfloat16)
        cfz = torch.zeros(128, 1, 24)
        cfz[:, 0, 0:4] = pre
        rk = k[1](xb.unsqueeze(0), cfz, (torch.rand(D, generator=g) * 2).to(torch.bfloat16))
        col = (pre.double().unsqueeze(1) * xb.double()).sum(0)
        err = abs(float(rk[0, 0]) / float(1 / torch.sqrt((col ** 2).mean() + 1e-5)) - 1)
        assert bool((rk == rk[0, 0]).all()) and err <= (1e-6 if cancel is None else 1e-4), (sd, err)


def _multi_rank(kern, args_per_rank, W):
    import numpy as np
    from nki._simulator import simulate_kernel_multi_rank

    res = simulate_kernel_multi_rank(nki.jit(kern), args_per_rank, [{} for _ in range(W)], W, lnc=2)
    return [tuple(np.asarray(o) for o in r) if isinstance(r, tuple) else (np.asarray(r),) for r in res]


@pytest.mark.parametrize("N", [1, 4])
def test_all_reduce_multi_rank(N):
    """4 simulated ranks: per-group sums of exactly representable partials are exact on every rank (each group of n
    contiguous ranks holds the same partials, as the attention site's two TP32 halves)."""
    import numpy as np

    W = 4
    ints = [((np.arange(N * D) % 7 + 1) * 8.0 ** r * (1 + np.arange(N * D) // D)).astype(np.float32).reshape(N, D)
            for r in range(W)]
    for n in (1, 2, 4):
        parts = [ints[r % n] for r in range(W)]
        exact = np.sum(ints[:n], axis=0).astype(np.float32)
        res = _multi_rank(ML.make_gather_kernels(n, W)[2], [(p,) for p in parts], W)
        assert all(r[0].tobytes() == exact.tobytes() for r in res), (N, n)


def test_boundary_multi_rank_vs_sum():
    """4 simulated ranks, n 2, N 1: the boundary kernel on per-rank partials == the 1-rank kernel on their in-kernel sum,
    bit for bit on every rank."""
    import ml_dtypes
    import numpy as np

    W, n, N = 4, 2, 1
    g = torch.Generator().manual_seed(3)
    wa, wb = wset(g), wset(g)
    nwa, nwb = (torch.rand(D, generator=g) * 2).to(torch.bfloat16), (torch.rand(D, generator=g) * 2).to(torch.bfloat16)
    s = streams_like(N, 950)
    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    parts = [part_like(N, 960 + r % n).numpy() for r in range(W)]
    _, z0 = ML.pre_norm_z(s, wa, nwa)
    args = [(p, bf(s), z0.numpy(), bf(wb["fnT"]), wb["cst128"].numpy(), bf(nwb)) for p in parts]
    outs = _multi_rank(ML.make_gather_kernels(n, W)[0], args, W)
    y = torch.from_numpy(_multi_rank(ML.make_gather_kernels(n, W)[2], [(p,) for p in parts], W)[0][0].copy())
    ref = ML.gpost_pre_norm_z(y, s, z0, wb, nwb, 1)
    assert all(all(a.tobytes() == b.tobytes() for a, b in zip(o, outs[0])) for o in outs)
    for a, r in zip(outs[0], ref):
        rb = r.contiguous().view(torch.int16) if r.dtype == torch.bfloat16 else r.contiguous()
        assert np.ascontiguousarray(a).tobytes() == rb.numpy().tobytes()


def test_kernel_names_and_cache_keys():
    from libtorch_neuronx_lite.nki.nki_cache import create_nki_cache_key

    keys = {}
    for n in (1, 32, 64):
        ks = ML.make_gather_kernels(n, 64)
        assert all(k.__qualname__.startswith(p) for k, p in zip(ks, ML.COLLECTIVE_KERNELS)), [k.__qualname__ for k in ks]
        keys[ks[2].__qualname__] = create_nki_cache_key(ks[2], {"part": torch.zeros(1, D)}, (2,),
                                                        frontend_name="TracerFrontend")
    assert len(keys) == 3 and len(set(keys.values())) == 3, keys


def test_collective_detection_flags_gather_kernels():
    """A region whose only collective sits inside a wrap_nki kernel must be lowered / loaded with collective context:
    the detector reports the all-reduce kernels and not the others."""
    import torch.fx as fx
    from libtorch_neuronx_lite._compiler.neuron_dynamo_backend import backend as B
    from libtorch_neuronx_lite.nki import nki_hop as H

    ML.install_collective_detection()
    ML.install_collective_detection()  # idempotent
    assert getattr(B._has_collectives_in_graph, "_glm_cc", False)

    def gm_with(func):
        idx = H.kernel_registry.add(func, ["part"])
        gr = fx.Graph()
        x = gr.placeholder("x")
        gr.output(gr.call_function(H.nki_kernel_wrapper, (), dict(kernel_idx=idx, args=[x])))
        return fx.GraphModule(torch.nn.Module(), gr)

    assert all(B._has_collectives_in_graph(gm_with(k)) for k in ML.make_gather_kernels(64, 64))
    assert not B._has_collectives_in_graph(gm_with(ML.hc_pre_norm20z_tkg))


# ------------------------------------------------------------------------------------------- neuronx-cc / BIRSim
def _birsim():
    pytest.importorskip("neuronxcc")
    from merlin.serving.glm5_flash.sim.birsim import birsim_run, has_birsim

    if not has_birsim():
        pytest.skip("nki / neuronx-cc BIRSim not installed on this host")
    return birsim_run


@pytest.mark.parametrize("N", [1, 4])
def test_birsim_vs_fused20(N):
    """neuronx-cc + BIRSim, 1-rank all-reduce: the entry's h and pre | post, the block end and the boundary's new
    streams bitwise fused20's kernels (also under BIRSim); the boundary's comb logits / pre / post within 1e-5 of the
    fp32 reference on its own streams (no farther than fused20's), h within bf16 noise (5e-3)."""
    import ml_dtypes
    import numpy as np

    birsim_run = _birsim()
    g = torch.Generator().manual_seed(11)
    wa, wb = wset(g), wset(g)
    nw = (torch.rand(D, generator=g) * 2).to(torch.bfloat16)
    s = streams_like(N, 40 + N)
    part = part_like(N, 50 + N).numpy()
    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731

    def run(k, **kw):
        o = birsim_run(k, 2, kw)
        return [np.ascontiguousarray(np.asarray(x)) for x in (o if isinstance(o, (tuple, list)) else (o,))]

    def same(a, b):
        return all(x.tobytes() == y.tobytes() for x, y in zip(a, b))

    from merlin.serving.glm5_flash.neuron.ops import mhc_nki as F

    kp, ke, ks = ML.make_gather_kernels(1, 1)
    pi = dict(streams=bf(s), fnT=bf(wa["fnT"]), cst=wa["cst128"].numpy(), nw=bf(nw))
    h0, c0 = run(F.hc_pre_norm20_tkg, **pi)
    h1, z1 = run(ML.hc_pre_norm20z_tkg, **pi)
    c0, z1 = c0.reshape(128, N, 24), z1.reshape(128, N, 24)
    assert same([h0, c0[:, :, :8]], [h1, z1[:, :, :8]])
    assert same(run(F.hc_post20_tkg, y=part, streams=bf(s), coef=c0),
                run(ke, part=part, streams=bf(s), coefz_prev=z1))
    bw = dict(fnT=bf(wb["fnT"]), cst=wb["cst128"].numpy(), nw=bf(nw))
    s0, h0b, c0b = run(F.hc_post_pre_norm20_tkg, y=part, streams=bf(s), coef_in=c0, **bw)
    s1, h1b, z1b = run(kp, part=part, streams=bf(s), coefz_prev=z1, **bw)
    assert same([s0], [s1])
    assert same(run(ks, part=part), [part])
    # h and the coefficients against the fp32 reference on BIRSim's own new streams (the simulator's differ in a few
    # bf16 ulps: its VectorE reciprocals in the deferred Sinkhorn round differently), next to fused20's
    def t(a, dt, shape):
        return torch.from_numpy(a.copy()).view(dt).reshape(shape) if dt == torch.float32 else \
            torch.from_numpy(a.view(np.int16).copy()).view(dt).reshape(shape)

    x = t(s1, torch.bfloat16, (N, 4, D)).float()
    pre_r, post_r, z_r, h_r = reference(x, wb, nw)
    k1, k0 = t(z1b, torch.float32, (128, N, 24))[0], t(c0b, torch.float32, (128, N, 24))[0]
    assert rel(k1[:, 8:], z_r[:, 8:]) <= 1e-5
    assert rel(k1[:, :4], pre_r) <= min(1e-5, rel(k0[:, :4], pre_r))
    assert rel(k1[:, 4:8], post_r) <= min(1e-5, rel(k0[:, 4:8], post_r))
    assert rel(t(h1b, torch.bfloat16, (N, D)).float(), h_r) <= 5e-3
    assert rel(t(h0b, torch.bfloat16, (N, D)).float(), h_r) <= 5e-3


def test_neff_world64():
    """Every all-reduce kernel compiles to a NEFF with its 64-rank collective at LNC2 (n 32 / 64, N 1 / 4)."""
    import tempfile
    from dataclasses import replace

    import ml_dtypes
    import numpy as np

    _birsim()
    from nki.compiler.driver import _compile_bir_to_neff
    from nki.framework.compiled import CompileKernel, compile_kernel_to_nir

    w = wset(torch.Generator().manual_seed(1))
    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    nw = bf(torch.ones(D, dtype=torch.bfloat16))
    for N in (1, 4):
        st = bf(torch.zeros(N, 4, D, dtype=torch.bfloat16))
        part, cz = np.zeros((N, D), np.float32), np.zeros((128, N, 24), np.float32)
        ins = (dict(part=part, streams=st, coefz_prev=cz, fnT=bf(w["fnT"]), cst=w["cst128"].numpy(), nw=nw),
               dict(part=part, streams=st, coefz_prev=cz), dict(part=part))
        for n in (32, 64):
            for f, i in zip(ML.make_gather_kernels(n, 64), ins):
                with tempfile.TemporaryDirectory() as art:
                    k = CompileKernel(func=f, lnc=2, target="trn2", artifacts_dir=art)
                    opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"))
                    nir = compile_kernel_to_nir(k, inputs=i, compile_opts=opts,
                                                frontend=k._frontend_cls(enable_backend_opt=False), enable_cache=False)
                    _compile_bir_to_neff(nir, opts, i)
                    assert os.path.getsize(os.path.join(art, "kernel.neff")) > 0, (N, f.__name__)
