"""GDN op family vs the CPU fp32 reference, layer-0 weights of Qwen3.8-Flash-Next.

Run in the image on device (one logical core is enough):
    scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=0 -- python -m pytest flashnext/neuron/tests/test_gdn.py -q -s
``GDN_TEST_DEVICE=cpu`` runs the torch impls eagerly on CPU (fast logic check, nki tests skipped).
``-k`` selects; results are also appended to ``logs/gdn/test_results.jsonl`` (op, impl, shape, rel errs).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G
from merlin.serving.qwen3_8_flash_next.reference.ops import gdn as R

ON_CPU = os.environ.get("GDN_TEST_DEVICE", "neuron") == "cpu"
TOL = 2e-2  # BF16 activations / weights vs fp32 reference
LOG = Path(__file__).resolve().parents[5] / "logs" / "gdn" / "test_results.jsonl"

torch._dynamo.config.cache_size_limit = 512
torch._dynamo.config.recompile_limit = 512
torch._dynamo.config.accumulated_recompile_limit = 4096

NKI_IMPLS = [] if ON_CPU else ["nki"]


def _lnc() -> int:
    return int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))


# ------------------------------------------------------------------------------------------------ helpers


def dev():
    if ON_CPU:
        return torch.device("cpu")
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    return rt.device(0)


def run(fn, *args):
    """Run ``fn`` as one compiled region on device (eager on CPU) and return the outputs on CPU."""
    if ON_CPU:
        out = fn(*args)
    else:
        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

        out = rt.compile(lambda *a: _contig(fn(*a)))(*args)
        rt.wait(out)
    return tree_cpu(out)


def _contig(o):
    """Region outputs must be contiguous to be copied to host (views of region outputs fail in .cpu())."""
    if isinstance(o, torch.Tensor):
        return o.contiguous()
    if isinstance(o, (tuple, list)):
        return type(o)(_contig(x) for x in o)
    return o


def tree_cpu(o):
    if isinstance(o, torch.Tensor):
        return o.detach().cpu()
    if isinstance(o, (tuple, list)):
        return type(o)(tree_cpu(x) for x in o)
    return o


def rel(a, b) -> float:
    a, b = a.detach().cpu().float(), b.detach().cpu().float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def record(test, **kw):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    kw = {"test": test, "device": "cpu" if ON_CPU else "neuron", "time": time.strftime("%H:%M:%S"), **kw}
    print(json.dumps(kw))
    with open(LOG, "a") as f:
        f.write(json.dumps(kw) + "\n")


def _random_gdn_weights(seed=0, H=2560, hk=16, hv=48, d=128):
    """Random weights of the real layer shapes and checkpoint dtypes (hosts without the checkpoint)."""
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s, sc: (torch.randn(*s, generator=g) * sc).bfloat16()  # noqa: E731
    C = (2 * hk + hv) * d
    return {"qkv": rn(C, H, sc=H**-0.5), "z": rn(hv * d, H, sc=H**-0.5), "b": rn(hv, H, sc=H**-0.5),
            "a": rn(hv, H, sc=H**-0.5), "conv": rn(C, 4, sc=0.3), "A_log": torch.log(torch.rand(hv, generator=g) * 15 + 1),
            "dt_bias": torch.randn(hv, generator=g) * 0.5, "norm": (1 + 0.1 * torch.randn(d, generator=g)).bfloat16(),
            "out": rn(H, hv * d, sc=(hv * d) ** -0.5)}


@pytest.fixture(scope="module")
def w_full():
    try:
        return G.load_gdn_weights()
    except FileNotFoundError:
        return _random_gdn_weights()


@pytest.fixture(scope="module")
def w32(w_full):
    return {k: v.float() for k, v in w_full.items()}


_DEV_W: dict = {}


def dev_weights(w_full, tp=1, rank=0, impls=("torch",)):
    key = (tp, rank, impls)
    if key not in _DEV_W:
        w = G.shard_gdn_weights(w_full, rank, tp) if tp > 1 else w_full
        _DEV_W[key] = G.prepare_gdn_weights(w, dev(), impls=impls)
    return _DEV_W[key]


def gen_states(w32, n, seed=0, warm=48):
    """Realistic incoming states: the reference run over ``warm`` random tokens, n independent requests
    (batched through the reference by folding requests into heads / channels). Returns conv [n, C, 3] bf16
    and ssm [n, HV, dk, dv] fp32."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(warm, n, 2560, generator=gen).bfloat16().float()
    mixed, z, b, a = R.gdn_in_proj(x, w32["qkv"], w32["z"], w32["b"], w32["a"], 128)  # [warm, n, ...]
    C = mixed.shape[-1]
    conv_w = w32["conv"].repeat(n, 1)
    y, conv_state = R.gdn_causal_conv1d(mixed.reshape(warm, n * C), conv_w, None)
    q, k, v = R.gdn_split_qkv(y.reshape(warm * n, C), 16, 48, 128, 128)
    g, beta = R.gdn_gating(a.reshape(warm * n, 48), b.reshape(warm * n, 48), w32["A_log"], w32["dt_bias"])
    fold = lambda t: t.reshape(warm, n * 48, *t.shape[3:])  # noqa: E731
    _, S = R.gdn_chunked(fold(q.reshape(warm, n, 48, 128)), fold(k.reshape(warm, n, 48, 128)),
                         fold(v.reshape(warm, n, 48, 128)), g.reshape(warm, n * 48), beta.reshape(warm, n * 48),
                         None, 128**-0.5)
    return conv_state.reshape(n, C, 3).bfloat16(), S.reshape(n, 48, 128, 128)


def ref_mixer(x, w32, conv_state, ssm, mode="chunked"):
    """Reference GDN mixer for ONE request: x [T, H] -> (y [T, H], conv [C, 3], ssm [HV, dk, dv])."""
    mixed, z, b, a = R.gdn_in_proj(x.float(), w32["qkv"], w32["z"], w32["b"], w32["a"], 128)
    y, cs = R.gdn_causal_conv1d(mixed, w32["conv"], None if conv_state is None else conv_state.float())
    q, k, v = R.gdn_split_qkv(y, 16, 48, 128, 128)
    g, beta = R.gdn_gating(a, b, w32["A_log"], w32["dt_bias"])
    core = R.gdn_chunked if mode == "chunked" else R.gdn_recurrent
    o, S = core(q, k, v, g, beta, ssm, 128**-0.5)
    out = R.gdn_output(o, z, w32["norm"], w32["out"], 1e-6, "sigmoid", torch.float32)
    return out, cs, S


def ref_decode(x, w32, conv, ssm):
    """x [B, L, H]; per-request reference recurrence. Returns y [B, L, H], conv [B, L, C, 3], ssm [B, L, ...]."""
    B, L, _ = x.shape
    ys, cs_all, ss_all = [], [], []
    for i in range(B):
        c, s = conv[i], ssm[i]
        yl, cl, sl = [], [], []
        for t in range(L):
            y, c, s = ref_mixer(x[i, t : t + 1], w32, c, s, "recurrent")
            yl.append(y[0])
            cl.append(c)
            sl.append(s)
        ys.append(torch.stack(yl))
        cs_all.append(torch.stack(cl))
        ss_all.append(torch.stack(sl))
    return torch.stack(ys), torch.stack(cs_all), torch.stack(ss_all)


def hidden(shape, seed):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).bfloat16()


# ------------------------------------------------------------------------------------------------ per-op tests


@pytest.mark.parametrize("T", [1, 127, 2048])
def test_in_proj(w_full, w32, T):
    x = hidden((T, 2560), 1)
    wd = dev_weights(w_full)
    ref = R.gdn_in_proj(x.float(), w32["qkv"], w32["z"], w32["b"], w32["a"], 128)
    for impl, fn in [
        ("torch", lambda x: G.gdn_in_proj(x, *G.in_proj_parts(wd["qkvzba"], 10240, 48, 128), 128)),
        ("torch_fused", lambda x: G.gdn_in_proj_fused(x, wd["qkvzba"], 10240, 48, 128)),
    ]:
        out = run(fn, x.to(dev()))
        errs = [rel(o, r) for o, r in zip(out, ref)]
        record("in_proj", impl=impl, T=T, rel=max(errs))
        assert max(errs) < TOL


@pytest.mark.parametrize("impl", ["torch"] + NKI_IMPLS)
@pytest.mark.parametrize("T", [1, 127, 128, 2048, 8192])
def test_causal_conv1d(w_full, w32, impl, T):
    gen = torch.Generator().manual_seed(T)
    x = (torch.randn(T, 10240, generator=gen)).bfloat16()
    st = torch.randn(10240, 3, generator=gen).bfloat16()
    ry, rs = R.gdn_causal_conv1d(x.float(), w32["conv"], st.float())
    wd = dev_weights(w_full)
    fn = G.IMPLS["gdn_causal_conv1d"][impl]
    y, s = run(lambda x, w, st: fn(x, w, st), x.to(dev()), wd["conv"], st.to(dev()))
    record("causal_conv1d", impl=impl, T=T, rel_y=rel(y, ry), rel_state=rel(s, rs))
    assert rel(y, ry) < TOL and rel(s, rs) < 1e-6


@pytest.mark.parametrize("impl", ["torch"] + NKI_IMPLS)
@pytest.mark.parametrize("B,L", [(1, 1), (64, 1), (8, 3)])
def test_conv1d_decode(w_full, w32, impl, B, L):
    gen = torch.Generator().manual_seed(B)
    x = torch.randn(B, L, 10240, generator=gen).bfloat16()
    st = torch.randn(B, 10240, 3, generator=gen).bfloat16()
    wd = dev_weights(w_full)
    fn = G.IMPLS["gdn_conv1d_decode"][impl]
    y, s = run(lambda x, st, w: fn(x, st, w, all_states=True), x.to(dev()), st.to(dev()), wd["conv"])
    for i in range(B):
        ry, _ = R.gdn_causal_conv1d(x[i].float(), w32["conv"], st[i].float())
        assert rel(y[i], ry) < TOL
        c = st[i].float()
        for t in range(L):
            _, c = R.gdn_causal_conv1d(x[i, t : t + 1].float(), w32["conv"], c)
            assert rel(s[i, t], c) < 1e-6
    record("conv1d_decode", impl=impl, B=B, L=L, ok=True)


def test_split_gating(w_full, w32):
    T = 300
    gen = torch.Generator().manual_seed(3)
    mixed = torch.randn(T, 10240, generator=gen).bfloat16()
    a = torch.randn(T, 48, generator=gen).bfloat16()
    b = torch.randn(T, 48, generator=gen).bfloat16()
    wd = dev_weights(w_full)
    q, k, v, g, beta = run(
        lambda m, a, b, al, dt: (*G.gdn_split_qkv(m, 16, 48, 128, 128), *G.gdn_gating(a, b, al, dt)),
        mixed.to(dev()), a.to(dev()), b.to(dev()), wd["A_log"], wd["dt_bias"],
    )
    rq, rk, rv = R.gdn_split_qkv(mixed.float(), 16, 48, 128, 128)
    rg, rb = R.gdn_gating(a.float(), b.float(), w32["A_log"], w32["dt_bias"])
    errs = dict(q=rel(q, rq), k=rel(k, rk), v=rel(v, rv), g=rel(g, rg), beta=rel(beta, rb))
    record("split_gating", impl="torch", T=T, **errs)
    assert max(errs.values()) < 1e-5


@pytest.mark.parametrize("impl", ["torch"] + NKI_IMPLS)
@pytest.mark.parametrize("T", [1, 127, 128, 512, 2048, 8192])
def test_chunked_core(w_full, w32, impl, T):
    if impl == "torch" and T == 127 and not ON_CPU:
        pytest.xfail("neuronx-cc 2.28 NCC_IBIR243 on the standalone bf16-input region (mixer path passes)")
    x = hidden((T, 2560), T)
    conv0, ssm0 = gen_states(w32, 1, seed=T)
    mixed, z, b, a = R.gdn_in_proj(x.float(), w32["qkv"], w32["z"], w32["b"], w32["a"], 128)
    y, _ = R.gdn_causal_conv1d(mixed, w32["conv"], conv0[0].float())
    q, k, v = R.gdn_split_qkv(y, 16, 48, 128, 128)
    g, beta = R.gdn_gating(a, b, w32["A_log"], w32["dt_bias"])
    ro, rS = R.gdn_chunked(q, k, v, g, beta, ssm0[0], 128**-0.5)
    qn, kn, _ = G.gdn_split_qkv(y, 16, 48, 128, 128, expand=False)
    fn = G.IMPLS["gdn_chunked"][impl]
    d = dev()
    kw = {"mask_pack": dev_weights(w_full)["mask_pack"]} if impl == "nki" else {}
    o, S = run(lambda q, k, v, g, b, s: fn(q, k, v, g, b, s, 128**-0.5, **kw),
               qn.bfloat16().to(d), kn.bfloat16().to(d), v.bfloat16().to(d), g.to(d), beta.to(d), ssm0[0].to(d))
    record("chunked_core", impl=impl, T=T, rel_o=rel(o, ro), rel_state=rel(S, rS))
    assert rel(o, ro) < TOL and rel(S, rS) < TOL


@pytest.mark.parametrize("impl", ["torch"] + NKI_IMPLS)
@pytest.mark.parametrize("B,L", [(1, 1), (3, 1), (8, 1), (64, 1), (256, 1), (8, 2), (8, 4)])
def test_decode_core(w_full, w32, impl, B, L):
    """split + gating + recurrence + gated norm (gdn_decode_core); also gdn_recurrent for the torch impl."""
    gen = torch.Generator().manual_seed(B * 10 + L)
    conv_out = (torch.randn(B, L, 10240, generator=gen) * 0.5).bfloat16()
    z = torch.randn(B, L, 48, 128, generator=gen).bfloat16()
    a = torch.randn(B, L, 48, generator=gen).bfloat16()
    b = torch.randn(B, L, 48, generator=gen).bfloat16()
    _, ssm0 = gen_states(w32, min(B, 8), seed=B)
    ssm0 = ssm0.repeat((B + 7) // 8, 1, 1, 1)[:B] if B > 8 else ssm0
    # reference: fold requests into heads
    q, k, v = R.gdn_split_qkv(conv_out.float().reshape(B * L, 10240), 16, 48, 128, 128)
    g, beta = R.gdn_gating(a.float().reshape(B * L, 48), b.float().reshape(B * L, 48), w32["A_log"], w32["dt_bias"])
    sh = lambda t: t.reshape(B, L, 48, -1).transpose(0, 1).reshape(L, B * 48, -1)  # noqa: E731
    ro, rS = [], ssm0.reshape(B * 48, 128, 128)
    rSs = []
    for t in range(L):
        o_t, rS = R.gdn_recurrent(sh(q)[t : t + 1], sh(k)[t : t + 1], sh(v)[t : t + 1],
                                  g.reshape(B, L, 48)[:, t].reshape(1, B * 48),
                                  beta.reshape(B, L, 48)[:, t].reshape(1, B * 48), rS, 128**-0.5)
        ro.append(o_t[0].reshape(B, 48, 128))
        rSs.append(rS.reshape(B, 48, 128, 128))
    ro = torch.stack(ro, 1)
    rSs = torch.stack(rSs, 1)
    from merlin.serving.qwen3_8_flash_next.reference.ops.norms import rms_norm_gated

    ry = rms_norm_gated(ro, z.float(), w32["norm"], 1e-6, "sigmoid")
    dims = G.gdn_dims()
    wd = dev_weights(w_full)
    fn = G.IMPLS["gdn_decode_core"][impl]
    d = dev()
    y, S = run(lambda c, z, a, b, al, dt, nw, s: fn(c, z, a, b, al, dt, nw, s, dims, all_states=True),
               conv_out.to(d), z.to(d), a.to(d), b.to(d), wd["A_log"], wd["dt_bias"], wd["norm"], ssm0.to(d))
    record("decode_core", impl=impl, B=B, L=L, rel_y=rel(y, ry), rel_state=rel(S, rSs))
    assert rel(y, ry) < TOL and rel(S, rSs) < TOL


def test_output(w_full, w32):
    T = 200
    gen = torch.Generator().manual_seed(5)
    o = torch.randn(T, 48, 128, generator=gen) * 0.1
    z = torch.randn(T, 48, 128, generator=gen).bfloat16()
    wd = dev_weights(w_full)
    y = run(lambda o, z, nw, ow: G.gdn_output(o, z, nw, ow, 1e-6), o.to(dev()), z.to(dev()), wd["norm"], wd["out"])
    ry = R.gdn_output(o, z.float(), w32["norm"], w32["out"], 1e-6, "sigmoid", torch.float32)
    record("output", impl="torch", T=T, rel=rel(y, ry))
    assert rel(y, ry) < TOL


def test_unit_lower_inverse_cpu():
    L = torch.randn(4, 64, 64).tril(-1) * 0.3
    inv = G._unit_lower_inverse(L)
    eye = torch.eye(64)
    assert (inv @ (eye + L) - eye).abs().max() < 1e-4


# ------------------------------------------------------------------------------------------------ whole mixer


def _pools(dims, n, conv=None, ssm=None, conv_dtype=torch.bfloat16):
    cp, sp = G.new_state_pools(n, dims, "cpu", conv_dtype)
    if conv is not None:
        cp[: conv.shape[0]] = conv
        sp[: ssm.shape[0]] = ssm
    return cp, sp


def _prefill_dev(x, wd, cp, sp, slot, n_valid, dims, impl):
    """Run gdn_prefill as one region; returns (y, conv_pool, ssm_pool) on CPU (pools updated in place)."""
    d = dev()
    cpd, spd = cp.clone().to(d), sp.clone().to(d)

    def f(x, cpool, spool, slot, nv):
        return G.gdn_prefill(x, wd, cpool, spool, slot, nv, dims, impl=impl)

    y = run(f, x.to(d), cpd, spd, torch.tensor([slot]).to(d), torch.tensor([n_valid]).to(d))
    return y, cpd.cpu(), spd.cpu()


@pytest.mark.parametrize("impl", ["torch"] + NKI_IMPLS)
@pytest.mark.parametrize("T", [1, 127, 128, 512, 2048, 8192])
def test_prefill_mixer(w_full, w32, impl, T):
    """Whole mixer (in_proj..out_proj, pool gather/scatter) with an incoming state (chunked-prefill continuation)."""
    dims = G.gdn_dims()
    conv0, ssm0 = gen_states(w32, 2, seed=100 + T)
    x = hidden((T, 2560), T + 7)
    ry, rc, rs = ref_mixer(x, w32, conv0[1], ssm0[1])
    cp, sp = _pools(dims, 3, conv0, ssm0)
    y, cpo, spo = _prefill_dev(x, dev_weights(w_full), cp, sp, 1, T, dims, impl)
    errs = dict(rel_y=rel(y, ry), rel_conv=rel(cpo[1], rc), rel_ssm=rel(spo[1], rs))
    untouched = torch.equal(cpo[0], cp[0]) and torch.equal(spo[0], sp[0]) and torch.equal(spo[2], sp[2])
    record("prefill_mixer", impl=impl, T=T, tp=1, untouched=untouched, **errs)
    assert errs["rel_y"] < TOL and errs["rel_ssm"] < TOL and errs["rel_conv"] < 1e-2 and untouched


@pytest.mark.parametrize("impl", ["torch"] + NKI_IMPLS)
@pytest.mark.parametrize("T_valid,bucket", [(100, 128), (1, 128), (1900, 2048)])
def test_prefill_padding_invariance(w_full, w32, impl, T_valid, bucket):
    """Tail padding (random non-zero junk tokens) must not change the state or the valid outputs."""
    dims = G.gdn_dims()
    conv0, ssm0 = gen_states(w32, 1, seed=7)
    x = hidden((bucket, 2560), 11)
    ry, rc, rs = ref_mixer(x[:T_valid], w32, conv0[0], ssm0[0])
    cp, sp = _pools(dims, 1, conv0, ssm0)
    wd = dev_weights(w_full)
    y, cpo, spo = _prefill_dev(x, wd, cp, sp, 0, T_valid, dims, impl)
    # and the exact-length run (no padding) on device: padded run must match it closely
    y2, cpo2, spo2 = _prefill_dev(x[:T_valid], wd, cp, sp, 0, T_valid, dims, impl)
    errs = dict(rel_y=rel(y[:T_valid], ry), rel_conv=rel(cpo[0], rc), rel_ssm=rel(spo[0], rs),
                pad_vs_exact_ssm=rel(spo[0], spo2[0]), pad_vs_exact_conv=rel(cpo[0], cpo2[0]),
                finite=bool(torch.isfinite(y).all()))
    record("prefill_padding", impl=impl, T_valid=T_valid, bucket=bucket, **errs)
    assert errs["rel_y"] < TOL and errs["rel_ssm"] < TOL and errs["rel_conv"] < 1e-2
    # exact equality does not hold: the GEMM rounds differently at M=bucket vs M=T_valid
    assert errs["pad_vs_exact_conv"] < 1e-2 and errs["pad_vs_exact_ssm"] < 1e-2 and errs["finite"]


@pytest.mark.parametrize("impl", ["torch"] + NKI_IMPLS)
def test_prefill_chunked_continuation(w_full, w32, impl):
    """A 700-token prompt as chunks 256 + 300 (bucket 512) + 144 (bucket 256) through the pool, fresh slot."""
    dims = G.gdn_dims()
    x = hidden((700, 2560), 21)
    ry, rc, rs = ref_mixer(x, w32, None, None)
    cp, sp = _pools(dims, 2)
    cp[1] = 1.0  # junk in another slot; slot 0 is fresh (zeroed, as gdn_reset_slots does)
    wd = dev_weights(w_full)
    ys = []
    for s, e, bucket in [(0, 256, 256), (256, 556, 512), (556, 700, 256)]:
        xb = torch.zeros(bucket, 2560, dtype=torch.bfloat16)
        xb[: e - s] = x[s:e]
        y, cp, sp = _prefill_dev(xb, wd, cp, sp, 0, e - s, dims, impl)
        ys.append(y[: e - s])
    y = torch.cat(ys)
    errs = dict(rel_y=rel(y, ry), rel_conv=rel(cp[0], rc), rel_ssm=rel(sp[0], rs))
    record("prefill_continuation", impl=impl, T=700, **errs)
    assert errs["rel_y"] < TOL and errs["rel_ssm"] < TOL and errs["rel_conv"] < 1e-2


def _decode_dev(x, wd, cp, sp, slots, out_slots, dims, impl):
    d = dev()
    cpd, spd = cp.clone().to(d), sp.clone().to(d)

    def f(x, cpool, spool, slots, oslots):
        return G.gdn_decode(x, wd, cpool, spool, slots, oslots, dims, impl=impl)

    y = run(f, x.to(d), cpd, spd, slots.to(d), out_slots.to(d))
    return y, cpd.cpu(), spd.cpu()


DECODE_IMPLS = ["torch"] + NKI_IMPLS + (["nki_fused"] if (not ON_CPU and _lnc() == 1) else [])


@pytest.mark.parametrize("impl", DECODE_IMPLS)
@pytest.mark.parametrize("B", [1, 3, 8, 64, 256])
def test_decode_mixer(w_full, w32, impl, B):
    """B requests, states gathered from scattered pool slots and written to other slots."""
    dims = G.gdn_dims()
    nb = min(B, 16)
    conv0, ssm0 = gen_states(w32, nb, seed=B)
    reps = (B + nb - 1) // nb
    conv0 = conv0.repeat(reps, 1, 1)[:B]
    ssm0 = ssm0.repeat(reps, 1, 1, 1)[:B]
    nslots = 2 * B + 1
    perm = torch.randperm(nslots, generator=torch.Generator().manual_seed(B))
    slots, oslots = perm[:B], perm[B : 2 * B]
    cp, sp = _pools(dims, nslots)
    cp[slots], sp[slots] = conv0, ssm0
    x = hidden((B, 1, 2560), B + 3)
    ry, rc, rs = ref_decode(x, w32, conv0, ssm0)
    wd = dev_weights(w_full, impls=("torch", "nki_fused") if impl == "nki_fused" else ("torch",))
    y, cpo, spo = _decode_dev(x, wd, cp, sp, slots, oslots[:, None], dims, impl)
    errs = dict(rel_y=rel(y, ry), rel_conv=rel(cpo[oslots], rc[:, -1]), rel_ssm=rel(spo[oslots], rs[:, -1]),
                src_untouched=bool(torch.equal(spo[slots], sp[slots])))
    record("decode_mixer", impl=impl, B=B, L=1, tp=1, **errs)
    assert errs["rel_y"] < TOL and errs["rel_ssm"] < TOL and errs["rel_conv"] < 1e-2 and errs["src_untouched"]


@pytest.mark.parametrize("impl", ["torch"] + NKI_IMPLS)
@pytest.mark.parametrize("L", [2, 3, 4])
def test_decode_mtp_verify(w_full, w32, impl, L):
    """MTP verify: 1+k tokens per request, the state after every position is written to its own slot."""
    dims = G.gdn_dims()
    B = 4
    conv0, ssm0 = gen_states(w32, B, seed=L)
    nslots = B + B * L
    slots = torch.arange(B)
    oslots = torch.arange(B, B + B * L).reshape(B, L)
    cp, sp = _pools(dims, nslots, conv0, ssm0)
    x = hidden((B, L, 2560), 30 + L)
    ry, rc, rs = ref_decode(x, w32, conv0, ssm0)
    y, cpo, spo = _decode_dev(x, dev_weights(w_full), cp, sp, slots, oslots, dims, impl)
    errs = dict(rel_y=rel(y, ry), rel_conv=rel(cpo[oslots], rc), rel_ssm=rel(spo[oslots], rs))
    record("decode_mtp", impl=impl, B=B, L=L, **errs)
    assert errs["rel_y"] < TOL and errs["rel_ssm"] < TOL and errs["rel_conv"] < 1e-2


# ------------------------------------------------------------------------------------------------ tensor parallel


@pytest.mark.parametrize("impl", ["torch"] + NKI_IMPLS)
@pytest.mark.parametrize("tp", [2, 4, 8, 16])
def test_tp_prefill(w_full, w32, impl, tp):
    """Each rank's shard on device; partial outputs summed on CPU (= the all-reduce); states per shard."""
    T = 512
    conv0, ssm0 = gen_states(w32, 1, seed=55)
    x = hidden((T, 2560), 56)
    ry, rc, rs = ref_mixer(x, w32, conv0[0], ssm0[0])
    dims = G.gdn_dims(tp=tp)
    y_sum = torch.zeros(T, 2560)
    worst = {"conv": 0.0, "ssm": 0.0}
    for r in range(tp):
        c_r = G.shard_conv_channels(conv0[0], r, tp)
        s_r = ssm0[0, r * dims.hv : (r + 1) * dims.hv]
        cp, sp = _pools(dims, 1, c_r[None], s_r[None])
        y, cpo, spo = _prefill_dev(x, dev_weights(w_full, tp, r), cp, sp, 0, T, dims, impl)
        y_sum += y.float()
        worst["conv"] = max(worst["conv"], rel(cpo[0], G.shard_conv_channels(rc, r, tp)))
        worst["ssm"] = max(worst["ssm"], rel(spo[0], rs[r * dims.hv : (r + 1) * dims.hv]))
    errs = dict(rel_y=rel(y_sum, ry), rel_conv=worst["conv"], rel_ssm=worst["ssm"])
    record("tp_prefill", impl=impl, T=T, tp=tp, **errs)
    assert errs["rel_y"] < TOL and errs["rel_ssm"] < TOL and errs["rel_conv"] < 1e-2


@pytest.mark.parametrize("impl", ["torch"] + NKI_IMPLS)
@pytest.mark.parametrize("tp", [2, 4, 8, 16])
def test_tp_decode(w_full, w32, impl, tp):
    B = 8
    conv0, ssm0 = gen_states(w32, B, seed=66)
    x = hidden((B, 1, 2560), 67)
    ry, rc, rs = ref_decode(x, w32, conv0, ssm0)
    dims = G.gdn_dims(tp=tp)
    y_sum = torch.zeros(B, 1, 2560)
    worst = {"conv": 0.0, "ssm": 0.0}
    slots = torch.arange(B)
    for r in range(tp):
        c_r = G.shard_conv_channels(conv0, r, tp, dim=1)
        s_r = ssm0[:, r * dims.hv : (r + 1) * dims.hv]
        cp, sp = _pools(dims, B, c_r, s_r)
        y, cpo, spo = _decode_dev(x, dev_weights(w_full, tp, r), cp, sp, slots, slots[:, None], dims, impl)
        y_sum += y.float()
        worst["conv"] = max(worst["conv"], rel(cpo, G.shard_conv_channels(rc[:, -1], r, tp, dim=1)))
        worst["ssm"] = max(worst["ssm"], rel(spo, rs[:, -1, r * dims.hv : (r + 1) * dims.hv]))
    errs = dict(rel_y=rel(y_sum, ry), rel_conv=worst["conv"], rel_ssm=worst["ssm"])
    record("tp_decode", impl=impl, B=B, tp=tp, **errs)
    assert errs["rel_y"] < TOL and errs["rel_ssm"] < TOL and errs["rel_conv"] < 1e-2


# ------------------------------------------------------------------------------------------------ nki_fused2


class _SimKernel:
    """gdn_decode_fused_tkg through the NKI CPU simulator, launched like the wrap_nki kernel (``k[2](..)``). The
    simulator writes the numpy ssm pool (arg 2), copied back into the torch pool view afterwards (the device kernel
    writes the pool buffer)."""

    def __getitem__(self, grid):
        import ml_dtypes
        import nki

        from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_decode_nki as K

        def np_(t):
            t = t.detach().cpu().contiguous()
            return t.float().numpy().astype(ml_dtypes.bfloat16) if t.dtype == torch.bfloat16 else t.numpy().copy()

        def to_torch(o):  # bf16 outputs come back as ml_dtypes arrays; fp32 ones (an fp32 conv pool's) as they are
            t = torch.from_numpy(o.astype("float32"))
            return t if o.dtype == "float32" else t.to(torch.bfloat16)

        def call(*args):
            arrs = [np_(a) for a in args]
            yh, new_conv = nki.simulate(nki.jit(K.gdn_decode_fused_tkg))[grid](*arrs)
            args[2].copy_(torch.from_numpy(arrs[2]))
            return to_torch(yh), to_torch(new_conv)

        return call


@pytest.fixture
def fused2_kernel(monkeypatch):
    if ON_CPU:
        monkeypatch.setitem(G._K2, "k", _SimKernel())


def _check_fused2(w_full, w32, tp, B, L, pad, conv_dtype=torch.bfloat16, name="decode_fused2"):
    """impl="nki_fused2" at one rank layout (tp: 16/tp K and 48/tp V heads per rank), B requests x L tokens, every
    rank, partial outputs summed on CPU. vs the fp32 reference AND the torch impl: outputs, both per-position states,
    and every slot it does not write unchanged (but scratch slot 0). conv_dtype: the conv pool's dtype (fp32 = the
    AgentX contract; it holds BF16 activations).
    pad: the engine's padded row (slot 0, out_slots 0) and a request whose first out slot is its read slot."""
    nreal = B - 1 if pad else B
    conv0, ssm0 = gen_states(w32, B, seed=77)
    x = hidden((B, L, 2560), 78)
    ry, rc, rs = ref_decode(x[:nreal], w32, conv0[:nreal], ssm0[:nreal])
    dims = G.gdn_dims(tp=tp)
    nslots = 1 + B + B * L
    slots = torch.arange(1, B + 1)
    oslots = torch.arange(B + 1, B + 1 + B * L).reshape(B, L)
    if pad:
        slots[nreal], oslots[nreal] = 0, 0
        oslots[1, 0] = slots[1]  # write position 0's state over the slot it was read from
    sums = {i: torch.zeros(B, L, 2560) for i in ("torch", "nki_fused2")}
    worst = {}
    for r in range(tp):
        c_r = G.shard_conv_channels(conv0, r, tp, dim=1)
        s_r = ssm0[:, r * dims.hv : (r + 1) * dims.hv]
        cp, sp = _pools(dims, nslots, conv_dtype=conv_dtype)
        cp[slots[:nreal]], sp[slots[:nreal]] = c_r[:nreal].to(conv_dtype), s_r[:nreal]
        wd = dev_weights(w_full, tp, r, impls=("torch", "nki_fused2"))
        res = {i: _decode_dev(x, wd, cp, sp, slots, oslots, dims, i) for i in sums}
        rc_r = G.shard_conv_channels(rc.flatten(0, 1), r, tp, dim=1).reshape(nreal, L, -1, 3)
        rs_r = rs[:, :, r * dims.hv : (r + 1) * dims.hv]
        o_r = oslots[:nreal]
        for i, (y, cpo, spo) in res.items():
            assert cpo.dtype == conv_dtype
            sums[i] += y.float()
            for nm, e in (("conv", rel(cpo[o_r], rc_r)), ("ssm", rel(spo[o_r], rs_r))):
                worst[f"{i}_{nm}"] = max(worst.get(f"{i}_{nm}", 0.0), e)
        t, f = res["torch"], res["nki_fused2"]
        worst["vs_torch_conv_equal"] = worst.get("vs_torch_conv_equal", True) and bool(
            torch.equal(t[1][o_r], f[1][o_r]))
        worst["vs_torch_ssm"] = max(worst.get("vs_torch_ssm", 0.0), rel(f[2][o_r], t[2][o_r]))
        keep = torch.ones(nslots, dtype=torch.bool)
        keep[o_r.reshape(-1)] = False
        keep[0] = False  # scratch slot of the padded row: undefined
        worst["untouched"] = worst.get("untouched", True) and bool(
            torch.equal(f[1][keep], cp[keep]) and torch.equal(f[2][keep], sp[keep]))
    errs = dict(rel_y_torch=rel(sums["torch"][:nreal], ry), rel_y_fused2=rel(sums["nki_fused2"][:nreal], ry),
                rel_y_vs_torch=rel(sums["nki_fused2"][:nreal], sums["torch"][:nreal]), **worst)
    record(name, tp=tp, B=B, L=L, pad=pad, conv=str(conv_dtype), **errs)
    assert errs["rel_y_fused2"] < TOL and errs["rel_y_fused2"] <= 1.25 * errs["rel_y_torch"] + 1e-3
    assert errs["nki_fused2_ssm"] < TOL and errs["nki_fused2_conv"] < 1e-2 and errs["vs_torch_conv_equal"]
    assert errs["vs_torch_ssm"] < 1e-4 and errs["rel_y_vs_torch"] < 1e-2
    assert errs["untouched"]  # the in-place writes land only at out_slots


@pytest.mark.parametrize("pad", [False, True])
def test_decode_fused2_tp4(w_full, w32, fused2_kernel, pad):
    """Profile-A rank shapes: TP4 (4 K / 12 V heads), B=4 x L=2 MTP verify, bf16 conv pool."""
    _check_fused2(w_full, w32, 4, 4, 2, pad, name="decode_fused2_tp4")


@pytest.mark.parametrize("conv", ["bf16", "fp32"])
@pytest.mark.parametrize("L", [1, 2, 4])
def test_decode_fused2_tp8(w_full, w32, fused2_kernel, L, conv):
    """2-chip replica rank shapes: TP8 (2 K / 6 V heads, one K head per LNC program), B=16 requests x L = 1 + MTP
    draft tokens (16 / 32 / 64 rows), with the padded row; bf16 and fp32 (AgentX contract) conv pools."""
    _check_fused2(w_full, w32, 8, 16, L, True, torch.float32 if conv == "fp32" else torch.bfloat16,
                  name="decode_fused2_tp8")


def test_fused2_chained_steps(w_full, fused2_kernel):
    """nki_fused2 over 3 chained decode steps on the same pools, the engine's MTP slot layout (out_slots = the
    request's k + 1 candidate slots, one of them the read slot; the next step reads the accepted one) and a padded row
    on scratch slot 0, against the torch impl on its own copy of the pools: after every step the outputs agree, the
    written conv states are bitwise equal and the written ssm states within 1e-4 rel; the slot outside the batch is
    unchanged."""
    tp, B, L, r = 4, 4, 2, 2
    dims = G.gdn_dims(tp=tp)
    wd = dev_weights(w_full, tp, r, impls=("torch", "nki_fused2"))
    g = torch.Generator().manual_seed(5)
    nslots = 2 + (B - 1) * L
    cp, sp = G.new_state_pools(nslots, dims, "cpu")
    cp.normal_(generator=g)
    sp.normal_(generator=g).mul_(0.05)
    cand = [[1 + L * b + j for j in range(L)] for b in range(B - 1)]  # request b's MTP slots; the last slot unused
    acc = [c[0] for c in cand]
    pools = {i: (cp.clone().to(dev()), sp.clone().to(dev())) for i in ("torch", "nki_fused2")}
    live = torch.ones(nslots, dtype=torch.bool)
    live[0] = False
    for step in range(3):
        slots = torch.tensor(acc + [0])
        oslots = torch.tensor(cand + [[0] * L])
        x = hidden((B, L, 2560), 90 + step)
        out = {}
        for i, (c, s) in pools.items():
            def f(x, cpool, spool, sl, osl, i=i):
                return G.gdn_decode(x, wd, cpool, spool, sl, osl, dims, impl=i)

            out[i] = run(f, x.to(dev()), c, s, slots.to(dev()), oslots.to(dev()))
        (c0, s0), (c1, s1) = (tuple(t.cpu() for t in pools[i]) for i in ("torch", "nki_fused2"))
        d = dict(step=step, rel_y=rel(out["nki_fused2"][:B - 1], out["torch"][:B - 1]),
                 conv=bool(torch.equal(c1[live], c0[live])), rel_ssm=rel(s1[live], s0[live]),
                 untouched=bool(torch.equal(s1[-1], sp[-1]) and torch.equal(c1[-1], cp[-1])),
                 changed=not bool(torch.equal(s1[1:-1], sp[1:-1])))
        record("decode_fused2_chained", **d)
        assert d["rel_y"] < 1e-2 and d["rel_ssm"] < 1e-4 and all(d[k] for k in ("conv", "untouched", "changed")), d
        acc = [c[(b + step + 1) % L] for b, c in enumerate(cand)]  # accept a different position per request


def test_fused2_region_contract():
    """Consumed-pools contract of nki_fused2 (the kernel writes the ssm pool behind torch's back): in the engine's
    step program only the GDN stages name the gdn_conv / gdn_ssm pools, and the decode stage does nothing with them
    after the gdn_decode call; in gdn_decode the nki_fused2 branch returns straight from the kernel call."""
    import ast
    import inspect
    import re

    src = (Path(G.__file__).parents[1] / "engine" / "program.py").read_text()  # (importing it needs torch_xla)
    # every GDN stage path (prefill, varlen-window prefill per window and fused nki_wy, decode): call + reads list,
    # 2 pool references each; no other stage names the pools
    paths = len(re.findall(r"\bdef gdn\(", src))
    assert paths >= 3 and len(re.findall(r"gdn_(?:conv|ssm)\.", src)) == 4 * paths
    fns = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "gdn"]

    def calls(node, name):
        return [c for c in ast.walk(node) if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == name]

    dec = [f for f in fns if calls(f, "gdn_decode")]
    assert len(dec) == 1
    body = dec[0].body
    i = next(k for k, st in enumerate(body) if calls(st, "gdn_decode"))
    for st in body[i + 1:]:
        assert "gdn_conv" not in ast.unparse(st) and "gdn_ssm" not in ast.unparse(st), ast.unparse(st)
    g = inspect.getsource(G.gdn_decode)
    assert 'if impl == "nki_fused2":\n        return _decode_fused2(' in g


@pytest.mark.parametrize("tp, B, L, conv", [(4, 4, 2, "bf16"), (8, 16, 4, "fp32"), (8, 16, 1, "fp32")])
def test_fused2_self_test(w_full, fused2_kernel, tp, B, L, conv):
    """The engine's startup self-test of nki_fused2 passes at the profile-A rank shape (TP4, B 4 x L 2), at the
    2-chip replica's largest (TP8, B 16 x L 4, fp32 conv pool) and at the step AGENTX_2CHIP runs (B 16 x L 1), and
    catches a faulty kernel."""
    dims = G.gdn_dims(tp=tp)
    wd = dev_weights(w_full, tp, 1, impls=("torch", "nki_fused2"))
    eager = None if not ON_CPU else (lambda fn, *a: tree_cpu(fn(*a)))
    cd = torch.float32 if conv == "fp32" else torch.bfloat16
    r = G.fused2_self_test(wd, dims, dev(), B=B, L=L, conv_dtype=cd, run=eager)
    assert r["conv_equal"] and r["rel_ssm"] < 1e-4 and r["untouched"]
    if ON_CPU:
        good = G._K2["k"]

        class _Bad:
            def __getitem__(self, grid):
                def call(*a):
                    yh, nc = good[grid](*a)
                    a[2].mul_(1.01)  # every ssm state off by 1%, written slots included
                    return yh, nc
                return call

        G._K2["k"] = _Bad()
        with pytest.raises(RuntimeError):
            G.fused2_self_test(wd, dims, dev(), B=B, L=L, conv_dtype=cd, run=eager)
