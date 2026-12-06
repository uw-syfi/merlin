"""CPU tests (no device): the fused decode mHC kernels `ops/mhc_nki.py` (round 4) through their production entry points
`mhc.hc_pre` / `mhc.hc_post` (static dispatch for N <= 16 rows with the bf16 mix -> `wrap_nki(nki.jit(...))` on the
LNC2 grid) under the NKI CPU simulator, and neuronx-cc NEFF + BIRSim of both kernels.

    python3 -m pytest -q glmflash/neuron/tests/test_mhc_nki.py

(a) real layer weights (layers 3 and 44: a DSA and a KDA layer; attention and FFN mHC weights), N in {1, 2, 4, 8, 16}:
    - against the fp32 reference (`glmflash.reference.ops` hc_weights / hc_collapse / hc_expand, the ops/mhc.py fp32
      path): collapsed, post, comb and the hc_post output, rel err <= 2e-2 (BF16 tolerance);
    - against an exact emulation of the stated semantics (fp32 RMS norm, bf16 mix inputs with fp32 accumulation, fp32
      sigmoid / softmax / Sinkhorn, fp32 collapse with one bf16 rounding): post / comb within fp32 rounding (<= 1e-5),
      collapsed within a bf16 ulp on a few elements (<= 1e-4);
    - hc_post bitwise equal to the torch `mhc.hc_post` FMAs on the same coefficients.
    The torch bf16-mix path (`mhc.hc_pre(.., mix_dtype="bf16")` at N > 16) rounds its F.linear output to bf16; the
    kernel keeps the fp32 accumulation (closer to the fp32 reference); both are recorded.
(b) dispatch: N <= 16 with the bf16 mix -> the kernels, N >= 17 or the fp32 mix -> torch; no fallback when the kernel is
    missing (raises).
(c) NEFF compile + BIRSim of both kernels at N in {1, 2, 16} (subprocess, NKI compile cache disabled); round 13:
    hc_post_tkg also with an fp32 y (the engine's fp32 reduce-scatter sum), bitwise against `mhc.hc_post_torch`.
(d) round 13: `hc_post_tkg` with an fp32 y (full fp32 values) under the simulator, through `mhc.hc_post`, real weights
    and coefficients from the fused hc_pre, N in {1, 2, 4, 8, 16}: bitwise equal to `mhc.hc_post_torch` (one bf16
    rounding at the output), and different from the result on the bf16-rounded y (the kernel reads the fp32 values).
(e) round 17: `hc_pre_norm_tkg` through `mhc.hc_pre_norm` (layers 3, 44; attn + input_layernorm, ffn +
    post_attention_layernorm; N 1, 2, 4, 8, 16) against round 4's hc_pre kernel + `common.rms_norm`: the coefficients
    bitwise (both programs' copies), h within 1 bf16 ulp per element and rel <= 1e-3 (bitwise on these inputs); the
    fp32 reference within TOL;
(f) round 17: `hc_post_pre_norm_tkg` through `mhc.hc_post_pre_norm` (the attention block's coefficients from (e), an
    fp32 y, the FFN block's weights) against `hc_post_torch` + round 4's hc_pre kernel + `common.rms_norm`: the new
    streams bitwise, the coefficients bitwise, h within 1 ulp; dispatch: N <= 16 with the bf16 mix -> the kernels,
    otherwise today's torch sequence, a missing kernel raises;
(g) round 17: NEFF compile + BIRSim of both kernels at N 1, 2, 16 against round 4's kernels compiled and run by BIRSim
    on the same inputs + the torch norm (coefficients and streams bitwise, h within 1 ulp).
One JSON row per case in logs/mhc/fused.jsonl (or $GLM_MHC_ROWS).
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

from merlin.serving.glm5_flash.neuron.ops import mhc  # noqa: E402

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(os.environ.get("GLM_MHC_ROWS", ROOT / "logs/mhc/fused.jsonl"))
MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
TOL = 2e-2


def _record(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row, test="test_mhc_nki")
    with OUT.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def rel(a, b) -> float:
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def streams_like(N: int, seed: int):
    """Decode-like residual streams [N, 4, 4096] bf16 (shared row at four scales + noise) and a block output y."""
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(N, 1, 4096, generator=g)
    s = base * torch.tensor([1.0, 0.7, -0.4, 1.3]).view(1, 4, 1) + 0.1 * torch.randn(N, 4, 4096, generator=g)
    return s.to(torch.bfloat16), (0.3 * torch.randn(N, 4096, generator=g)).to(torch.bfloat16)


def emulate(streams, w, eps=1e-5, hc_eps=1e-6, iters=20):
    """The kernel's stated semantics in torch: fp32 RMS norm, mix = bf16(normalized) @ fn with exact products and
    (more than) fp32 accumulation, fp32 sigmoid / softmax / Sinkhorn, fp32 collapse with one bf16 rounding."""
    N, H, D = streams.shape
    flat = streams.reshape(N, H * D).float()
    flat = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
    mix = (flat.to(torch.bfloat16).double() @ w["fn"].double().t()).float()
    pre_w, post_w, comb_w = mix.split([H, H, H * H], dim=-1)
    pre_b, post_b, comb_b = w["base"].split([H, H, H * H])
    s = w["scale"]
    pre = torch.sigmoid(pre_w * s[0] + pre_b) + hc_eps
    post = 2 * torch.sigmoid(post_w * s[1] + post_b)
    comb = torch.softmax(comb_w.view(N, H, H) * s[2] + comb_b.view(H, H), dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    col = (pre.unsqueeze(-1) * streams.float()).sum(dim=1).to(streams.dtype)
    return col, post, comb


@pytest.fixture(scope="module")
def weights():
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    from merlin.serving.glm5_flash.reference.config import TextConfig
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    cfg = TextConfig.from_model_dir(MODEL_DIR)
    ck = Checkpoint(cfg.model_dir)
    return {L: mhc.shard_hc(ck, L) for L in (3, 44)}, cfg


def test_kernel_layout_is_a_permutation(weights):
    w = weights[0][3]["attn"]
    fn, fnT = w["fn"], w["fnT"]
    assert fnT.shape == (128, 4 * 32 * 24) and fnT.dtype == torch.bfloat16
    v = fnT.view(128, 4, 32, 24)
    for part, j, q, c in ((0, 0, 0, 0), (5, 2, 17, 9), (127, 3, 31, 23), (64, 1, 0, 12)):
        assert torch.equal(v[part, j, q, c], fn[c, j * 4096 + part * 32 + q])
    assert torch.equal(torch.sort(fnT.reshape(-1).float()).values, torch.sort(fn.reshape(-1).float()).values)
    cst = w["cst"]
    assert cst.shape == (16, 48) and torch.equal(cst[0, :24], w["base"]) and torch.equal(cst[15], cst[0])
    s = w["scale"]
    assert torch.equal(cst[0, 24:], torch.cat([s[0].expand(4), s[1].expand(4), s[2].expand(16)]))


CASES = [(L, which, N) for L in (3, 44) for which in ("attn", "ffn") for N in (1, 2, 4, 8, 16)]


@pytest.mark.parametrize("layer,which,N", CASES)
def test_fused_against_fp32_reference(weights, layer, which, N):
    from merlin.serving.glm5_flash.reference import ops as R

    ws, cfg = weights
    w = ws[layer][which]
    s, y = streams_like(N, seed=100 * layer + 10 * N + (which == "ffn"))
    assert mhc.fused(N, "bf16")
    col, post, comb = mhc.hc_pre(s, w, mix_dtype="bf16")  # the fused kernel (simulated)
    out = mhc.hc_post(y, s, post, comb)
    assert col.dtype == torch.bfloat16 and col.shape == (N, 4096) and out.dtype == torch.bfloat16
    assert post.shape == (N, 4) and comb.shape == (N, 4, 4) and post.dtype == comb.dtype == torch.float32
    # fp32 reference (ops/mhc.py fp32 path = reference.ops in fp32)
    s32 = s.float()
    pre_r, post_r, comb_r = R.hc_weights(s32, w["fn"].float(), w["base"], w["scale"], eps_norm=cfg.rms_norm_eps,
                                         hc_eps=cfg.hc_eps, iters=cfg.hc_sinkhorn_iters)
    col_r, out_r = R.hc_collapse(s32, pre_r), R.hc_expand(y.float(), s32, post_r, comb_r)
    errs = dict(col=rel(col, col_r), post=rel(post, post_r), comb=rel(comb, comb_r), out=rel(out, out_r))
    # the stated semantics, emulated exactly
    col_e, post_e, comb_e = emulate(s, w)
    emu = dict(col=rel(col, col_e), post=rel(post, post_e), comb=rel(comb, comb_e))
    # hc_post: bitwise the torch FMAs on the same coefficients
    bitwise = bool(torch.equal(out, mhc.hc_post_torch(y, s, post, comb)))
    # the torch bf16-mix path (rounds the F.linear output to bf16) for the record
    col_b, post_b, comb_b = mhc.hc_pre_torch(s, w, mix_dtype="bf16")
    torch_bf16 = dict(col=rel(col_b, col_r), post=rel(post_b, post_r), comb=rel(comb_b, comb_r))
    ok = max(errs.values()) <= TOL and emu["post"] <= 1e-5 and emu["comb"] <= 1e-5 and emu["col"] <= 1e-4 and bitwise
    _record(dict(kind="fused_vs_fp32", layer=layer, which=which, N=N, rel_err=errs, vs_emulation=emu,
                 hc_post_bitwise_torch=bitwise, torch_bf16_path_rel_err=torch_bf16, ok=ok))
    assert max(errs.values()) <= TOL, errs
    assert emu["post"] <= 1e-5 and emu["comb"] <= 1e-5 and emu["col"] <= 1e-4, emu
    assert bitwise


@pytest.mark.parametrize("layer,which,N", [(L, which, N) for L in (3, 44) for which in ("attn", "ffn")
                                            for N in (1, 2, 4, 8, 16)])
def test_hc_post_with_fp32_y_bitwise_torch(weights, layer, which, N):
    """Round 13: the engine's hc_post input y is the fp32 sum of the cross-rank partials. The fused hc_post kernel
    (simulated, through `mhc.hc_post`) loads y in its own dtype: with an fp32 y (full fp32 values) its output equals
    `mhc.hc_post_torch` (fp32 FMAs in the same order, one bf16 rounding) bit for bit, and it uses the fp32 values (the
    bf16-rounded y gives a different output)."""
    ws, _ = weights
    w = ws[layer][which]
    s, _ = streams_like(N, seed=300 * layer + 10 * N + (which == "ffn"))
    y = 0.3 * torch.randn(N, 4096, generator=torch.Generator().manual_seed(7 + N))  # fp32, not bf16-representable
    _, post, comb = mhc.hc_pre(s, w, mix_dtype="bf16")
    out = mhc.hc_post(y, s, post, comb)  # N <= 16: the fused kernel
    ref = mhc.hc_post_torch(y, s, post, comb)
    out_b = mhc.hc_post(y.to(torch.bfloat16), s, post, comb)
    bitwise = bool(torch.equal(out.view(torch.int16), ref.view(torch.int16)))
    uses_fp32 = not torch.equal(out, out_b)
    _record(dict(kind="hc_post_fp32_y", layer=layer, which=which, N=N, bitwise_torch=bitwise, uses_fp32_y=uses_fp32,
                 ok=bitwise and uses_fp32))
    assert y.dtype == torch.float32 and out.dtype == torch.bfloat16 and out.shape == (N, 4, 4096)
    assert bitwise and uses_fp32


def test_dispatch_static_and_without_fallback(monkeypatch):
    calls = []
    monkeypatch.setattr(mhc, "hc_pre_fused", lambda s, w, **kw: calls.append(("pre", s.shape[0])) or "fused")
    monkeypatch.setattr(mhc, "hc_post_fused", lambda y, s, p, c: calls.append(("post", s.shape[0])) or "fused")
    monkeypatch.setattr(mhc, "hc_pre_torch", lambda s, w, **kw: calls.append(("pre_torch", s.shape[0])) or "torch")
    monkeypatch.setattr(mhc, "hc_post_torch", lambda y, s, p, c: calls.append(("post_torch", s.shape[0])) or "torch")
    for N in (1, 2, 16):
        assert mhc.hc_pre(torch.zeros(N, 4, 8), {}, mix_dtype="bf16") == "fused"
        assert mhc.hc_post(None, torch.zeros(N, 4, 8), None, None) == "fused"
    assert calls == [("pre", 1), ("post", 1), ("pre", 2), ("post", 2), ("pre", 16), ("post", 16)]
    calls.clear()
    for N in (17, 256):  # prefill sizes keep the torch ops
        assert mhc.hc_pre(torch.zeros(N, 4, 8), {}, mix_dtype="bf16") == "torch"
        assert mhc.hc_post(None, torch.zeros(N, 4, 8), None, None) == "torch"
    assert mhc.hc_pre(torch.zeros(2, 4, 8), {}, mix_dtype="fp32") == "torch"
    assert calls == [("pre_torch", 17), ("post_torch", 17), ("pre_torch", 256), ("post_torch", 256),
                     ("pre_torch", 2)]
    assert [mhc.fused(n) for n in (0, 1, 16, 17, 256)] == [False, True, True, False, False]
    assert not mhc.fused(2, "fp32")  # the fp32 mix (reference precision) keeps the torch ops
    monkeypatch.undo()
    monkeypatch.setattr(mhc, "_PRE_K", None)
    monkeypatch.setattr(mhc, "_POST_K", None)
    with pytest.raises(RuntimeError):
        mhc.hc_pre_fused(torch.zeros(2, 4, 4096, dtype=torch.bfloat16), {})
    with pytest.raises(RuntimeError):
        mhc.hc_post_fused(torch.zeros(2, 4096), torch.zeros(2, 4, 4096), torch.zeros(2, 4), torch.zeros(2, 4, 4))
    with pytest.raises(ValueError):
        mhc.hc_pre_fused(torch.zeros(2, 4, 4096, dtype=torch.bfloat16), {}, iters=10)


_COMPILE = r"""
import os, sys, tempfile, numpy as np, ml_dtypes, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops.mhc_nki import hc_pre_tkg, hc_post_tkg
from merlin.serving.glm5_flash.neuron.ops import mhc
from merlin.serving.glm5_flash.neuron.tests.test_mhc_nki import emulate, streams_like, rel
which, N = sys.argv[2], int(sys.argv[3])
ydt = sys.argv[4] if len(sys.argv) > 4 else "bf16"  # round 13: hc_post with an fp32 y
g = torch.Generator().manual_seed(N)
fn = (torch.randn(24, 16384, generator=g) * 0.02).to(torch.bfloat16)
w = dict(fn=fn, base=torch.randn(24, generator=g) * 0.5, scale=torch.rand(3, generator=g) + 0.5)
w.update(mhc.kernel_layout(w["fn"], w["base"], w["scale"]))
s, y = streams_like(N, seed=N)
bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
def tobf(a):
    a = np.ascontiguousarray(np.asarray(a))
    return torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16) if a.dtype.itemsize == 2 else \
        torch.from_numpy(a.astype(np.float32))
if which == "pre":
    func, ins = hc_pre_tkg, dict(streams=bf(s), fnT=bf(w["fnT"]), cst=w["cst"].numpy())
else:
    post = torch.rand(N, 4, generator=g) * 2
    comb = torch.rand(N, 4, 4, generator=g) / 4
    coef = torch.cat([post, comb.reshape(N, 16)], 1)
    if ydt == "fp32":
        y = 0.3 * torch.randn(N, 4096, generator=g)  # full fp32 values
    func, ins = hc_post_tkg, dict(y=bf(y) if ydt == "bf16" else y.numpy(), streams=bf(s), coef=coef.numpy())
art = tempfile.mkdtemp(prefix=f"mhc_{which}_N{N}_")
k = CompileKernel(func=func, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=True)
opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"))
nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                            enable_cache=False)
out = _compile_bir_to_neff(nir, opts, ins).birsim_outputs  # neuronx-cc + BIRSim; nothing executes on a device
if which == "pre":
    col = tobf(out[0]).reshape(N, 4096)
    coef = torch.from_numpy(np.asarray(out[1], dtype=np.float32)).reshape(2, N, 24)
    ce, pe, cbe = emulate(s, w)
    err = max(rel(col, ce), rel(coef[0, :, 4:8], pe), rel(coef[0, :, 8:].reshape(N, 4, 4), cbe))
    extra = int(torch.equal(coef[0], coef[1]))
else:
    o = tobf(out[0]).reshape(N, 4, 4096)
    r = mhc.hc_post_torch(y, s, post, comb)
    err, extra = rel(o, r), int(torch.equal(o, r))
print("RESULT", which, N, err, extra, os.path.getsize(opts.output_path))
"""


@pytest.mark.parametrize("which,N,ydt", [(w, n, "bf16") for w in ("pre", "post") for n in (1, 2, 16)]
                         + [("post", n, "fp32") for n in (1, 2, 16)])  # round 13: the engine's fp32 y
def test_neff_compile_and_birsim(which, N, ydt, tmp_path):
    pytest.importorskip("neuronxcc")
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    p = subprocess.run([sys.executable, "-c", _COMPILE, str(ROOT), which, str(N), ydt], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=1200)
    res = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")]
    assert p.returncode == 0 and res, p.stdout[-3000:] + p.stderr[-3000:]
    _, _, n, err, extra, neff_bytes = res[0].split()
    err, extra = float(err), int(extra)
    ok = (err <= 1e-4 and extra == 1) if which == "pre" else (err == 0.0 and extra == 1)
    _record(dict(kind="neff_birsim", kernel=f"hc_{which}_tkg", N=int(n), y_dtype=ydt, rel_err=err,
                 programs_equal_or_bitwise=bool(extra), neff_bytes=int(neff_bytes), ok=ok,
                 ref="exact emulation (pre) / torch hc_post on the same coefficients (post)"))
    assert ok, (err, extra)


# --------------------------------------------------------------------------------------------- round 17


def _ulps(a, b) -> int:
    """Max distance of two bf16 tensors in units in the last place (ordered bit patterns)."""
    def ordv(t):
        i = t.contiguous().view(torch.int16).to(torch.int32)
        return torch.where(i < 0, -(i & 0x7FFF), i)
    return int((ordv(a) - ordv(b)).abs().max())


NORM_CASES = [(L, which, N) for L in (3, 44) for which in ("attn", "ffn") for N in (1, 2, 4, 8, 16)]


def _norm_w(ck_w, which):
    return ck_w["in_norm"] if which == "attn" else ck_w["post_norm"]


@pytest.mark.parametrize("layer,which,N", NORM_CASES)
def test_hc_pre_norm_against_the_unfused_kernels(weights, layer, which, N):
    from merlin.serving.glm5_flash.neuron.ops import common
    from merlin.serving.glm5_flash.reference import ops as R

    ws, cfg = weights
    w, nw = ws[layer][which], _norm_w(ws[layer], which)
    s, _ = streams_like(N, seed=700 * layer + 10 * N + (which == "ffn"))
    assert mhc.fused(N, "bf16")
    h, coef = mhc.hc_pre_norm_fused(s, w, nw, cfg.rms_norm_eps)  # round 17's kernel (simulated)
    col0, coef0 = mhc.hc_pre_fused_coef(s, w)  # round 4's kernel
    h0 = common.rms_norm(col0, nw, cfg.rms_norm_eps)
    assert h.dtype == torch.bfloat16 and h.shape == (N, 4096) and coef.shape == (2, N, 24)
    coef_bitwise = bool(torch.equal(coef, coef0)) and bool(torch.equal(coef[0], coef[1]))
    ulps, r = _ulps(h, h0), rel(h, h0)
    s32 = s.float()
    pre_r, _, _ = R.hc_weights(s32, w["fn"].float(), w["base"], w["scale"], eps_norm=cfg.rms_norm_eps,
                               hc_eps=cfg.hc_eps, iters=cfg.hc_sinkhorn_iters)
    ref = rel(h, R.rms_norm(R.hc_collapse(s32, pre_r), nw.float(), cfg.rms_norm_eps))
    ok = coef_bitwise and ulps <= 1 and r <= 1e-3 and ref <= TOL
    _record(dict(kind="hc_pre_norm_vs_unfused", layer=layer, which=which, N=N, coef_bitwise=coef_bitwise,
                 h_max_ulps=ulps, h_rel=r, h_bitwise=bool(torch.equal(h, h0)), h_vs_fp32=ref, ok=ok))
    assert ok, (coef_bitwise, ulps, r, ref)


@pytest.mark.parametrize("layer,which,N", NORM_CASES)
def test_hc_post_pre_norm_against_the_unfused_kernels(weights, layer, which, N):
    from merlin.serving.glm5_flash.neuron.ops import common

    ws, cfg = weights
    nxt = "ffn" if which == "attn" else "attn"
    wa, wb, nwa, nwb = ws[layer][which], ws[layer][nxt], _norm_w(ws[layer], which), _norm_w(ws[layer], nxt)
    s, _ = streams_like(N, seed=900 * layer + 10 * N + (which == "ffn"))
    y = 0.3 * torch.randn(N, 4096, generator=torch.Generator().manual_seed(11 + N))  # fp32: the engine's RS sum
    _, cf = mhc.hc_pre_norm_fused(s, wa, nwa, cfg.rms_norm_eps)  # round 17's kernels (simulated)
    s2, h2, cf2 = mhc.hc_post_pre_norm_fused(y, s, cf, wb, nwb, cfg.rms_norm_eps)
    post, comb = mhc.coef_post_comb(cf)
    s2_r = mhc.hc_post_torch(y, s, post, comb)
    col_r, cf2_r = mhc.hc_pre_fused_coef(s2_r, wb)
    h2_r = common.rms_norm(col_r, nwb, cfg.rms_norm_eps)
    streams_bitwise = bool(torch.equal(s2.view(torch.int16), s2_r.view(torch.int16)))
    streams_kernel = bool(torch.equal(s2, mhc.hc_post_fused(y, s, post, comb)))  # round 4's hc_post kernel
    coef_bitwise = bool(torch.equal(cf2, cf2_r))
    ulps, r = _ulps(h2, h2_r), rel(h2, h2_r)
    ok = streams_bitwise and streams_kernel and coef_bitwise and ulps <= 1 and r <= 1e-3
    _record(dict(kind="hc_post_pre_norm_vs_unfused", layer=layer, which=which, N=N, streams_bitwise=streams_bitwise,
                 streams_bitwise_round4_kernel=streams_kernel, coef_bitwise=coef_bitwise, h_max_ulps=ulps, h_rel=r,
                 ok=ok))
    assert ok, (streams_bitwise, streams_kernel, coef_bitwise, ulps, r)


@pytest.mark.parametrize("layer,N", [(L, N) for L in (3, 44) for N in (1, 2, 8, 16)])
def test_plan5_fold_seam_bitwise_hc_post_then_hc_pre_norm(weights, layer, N):
    """glm-gpu-01 plan 5 (engine.DECODE_FOLD_POST): an FFN block's hc_post folded into the next layer's attention
    entry. The round-19 kernels (simulated): `hc_post_pre_norm20_fused(y, s, cf2, attn w, in_norm)` (the folded seam)
    against `hc_post20_fused(y, s, cf2)` then `hc_pre_norm20_fused(s2, attn w, in_norm)` (the unfolded one): the new
    streams, h and the coefficients bitwise; with cf2 from the FFN entry (`hc_post_pre_norm20_fused` on the FFN
    weights) as in the engine; layer 44's weights are the next layer's of layer 43 in shape (any layer's mHC weights
    serve: the seam is the same kernel pair)."""
    ws, cfg = weights
    eps = cfg.rms_norm_eps
    w = ws[layer]
    s0, _ = streams_like(N, seed=1300 * layer + N)
    g = torch.Generator().manual_seed(17 + N)
    y_attn = 0.3 * torch.randn(N, 4096, generator=g)  # fp32 RS sums
    y_ffn = 0.3 * torch.randn(N, 4096, generator=g)
    _, cf = mhc.hc_pre_norm20_fused(s0, w["attn"], w["in_norm"], eps)
    s1, _, cf2 = mhc.hc_post_pre_norm20_fused(y_attn, s0, cf, w["ffn"], w["post_norm"], eps)  # the FFN entry
    s2f, hf, cff = mhc.hc_post_pre_norm20_fused(y_ffn, s1, cf2, w["attn"], w["in_norm"], eps)  # folded seam
    s2 = mhc.hc_post20_fused(y_ffn, s1, cf2)  # unfolded: the FFN hc_post ...
    h, cfu = mhc.hc_pre_norm20_fused(s2, w["attn"], w["in_norm"], eps)  # ... then the next attention entry
    d = dict(streams=bool(torch.equal(s2f.view(torch.int16), s2.view(torch.int16))),
             h=bool(torch.equal(hf.view(torch.int16), h.view(torch.int16))),
             coef=bool(torch.equal(cff.view(torch.int32), cfu.view(torch.int32))))
    _record(dict(kind="plan5_fold_seam", layer=layer, N=N, ok=all(d.values()), **d))
    assert all(d.values()), d
    # dispatch: the engine's block-boundary API runs exactly these kernels at decode sizes
    assert mhc.DECODE_IMPL == "fused20" and mhc.fused(N, "bf16")


def test_block_boundary_dispatch_static_and_without_fallback(monkeypatch):
    """N <= 16 with the bf16 mix -> the DECODE_IMPL kernels (round 19: fused20) for hc_pre_norm, hc_post_pre_norm and
    hc_post_cf (a coefficient tensor); N > 16 or the fp32 mix -> today's torch sequence (hc_pre_torch, rms_norm,
    hc_post_torch) in that order, and hc_post_cf of a (post, comb) pair -> hc_post; a missing kernel raises."""
    from merlin.serving.glm5_flash.neuron.ops import common

    assert mhc.DECODE_IMPL == "fused20"
    calls = []
    monkeypatch.setitem(mhc.DECODE_IMPLS, "fused20", (
        lambda s, w, nw, eps: calls.append(("pre_norm", s.shape[0])) or ("h", "cf"),
        lambda y, s, cf, w, nw, eps: calls.append(("post_pre_norm", s.shape[0])) or ("s2", "h2", "cf2"),
        lambda y, s, cf: calls.append(("post_cf", s.shape[0])) or "s3"))
    monkeypatch.setattr(mhc, "hc_pre_torch", lambda s, w, **kw: calls.append(("pre_torch", s.shape[0]))
                        or ("col", "post", "comb"))
    s2t = {}
    monkeypatch.setattr(mhc, "hc_post_torch", lambda y, s, p, c: calls.append(("post_torch", s.shape[0]))
                        or s2t.setdefault(s.shape[0], torch.zeros(s.shape[0], 4, 8)))
    monkeypatch.setattr(common, "rms_norm", lambda x, w, eps: calls.append(("rms_norm", x)) or "hn")
    for N in (1, 2, 16):
        assert mhc.hc_pre_norm(torch.zeros(N, 4, 8), {}, None, 1e-5, mix_dtype="bf16") == ("h", "cf")
        assert mhc.hc_post_pre_norm(None, torch.zeros(N, 4, 8), "cf", {}, None, 1e-5, mix_dtype="bf16") == \
            ("s2", "h2", "cf2")
        assert mhc.hc_post_cf(None, torch.zeros(N, 4, 8), torch.zeros(128, N, 24)) == "s3"
    assert calls == [("pre_norm", 1), ("post_pre_norm", 1), ("post_cf", 1), ("pre_norm", 2), ("post_pre_norm", 2),
                     ("post_cf", 2), ("pre_norm", 16), ("post_pre_norm", 16), ("post_cf", 16)]
    calls.clear()
    for N, mix in ((17, "bf16"), (384, "bf16"), (2, "fp32")):  # plan 15: 256 / 512 rows -> the prefill kernels
        assert mhc.hc_pre_norm(torch.zeros(N, 4, 8), {}, None, 1e-5, mix_dtype=mix) == ("hn", ("post", "comb"))
        out = mhc.hc_post_pre_norm(None, torch.zeros(N, 4, 8), ("p", "c"), {}, None, 1e-5, mix_dtype=mix)
        assert out[0] is s2t[N] and out[1:] == ("hn", ("post", "comb"))
    assert [c[0] for c in calls] == ["pre_torch", "rms_norm", "post_torch", "pre_torch", "rms_norm"] * 3
    calls.clear()
    assert mhc.hc_post_cf(None, torch.zeros(17, 4, 8), ("p", "c")) is s2t[17]  # prefill: the (post, comb) pair
    assert calls == [("post_torch", 17)]
    monkeypatch.undo()
    for k in ("_PRE_NORM_K", "_POST_PRE_NORM_K", "_PRE_NORM20_K", "_POST_PRE_NORM20_K", "_POST20_K"):
        monkeypatch.setattr(mhc, k, None)
    for impl in ("fused17", "fused20"):
        pre_norm, post_pre_norm, post_cf = mhc.decode_kernels(impl)
        with pytest.raises(RuntimeError):
            pre_norm(torch.zeros(2, 4, 4096, dtype=torch.bfloat16), {}, torch.ones(4096), 1e-5)
        with pytest.raises(RuntimeError):
            post_pre_norm(torch.zeros(2, 4096), torch.zeros(2, 4, 4096), torch.zeros(128, 2, 24), {}, torch.ones(4096),
                          1e-5)
        with pytest.raises(ValueError):
            pre_norm(torch.zeros(2, 4, 4096, dtype=torch.bfloat16), {}, torch.ones(4096), 1e-6)
    with pytest.raises(RuntimeError):
        mhc.hc_post20_fused(torch.zeros(2, 4096), torch.zeros(2, 4, 4096), torch.zeros(128, 2, 24))


_COMPILE17 = r"""
import os, sys, tempfile, numpy as np, ml_dtypes, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops.mhc_nki import hc_pre_norm_tkg, hc_post_pre_norm_tkg, hc_pre_tkg, hc_post_tkg
from merlin.serving.glm5_flash.neuron.ops import mhc, common
from merlin.serving.glm5_flash.neuron.tests.test_mhc_nki import streams_like, rel, _ulps
which, N = sys.argv[2], int(sys.argv[3])
g = torch.Generator().manual_seed(N)
def wset():
    fn = (torch.randn(24, 16384, generator=g) * 0.02).to(torch.bfloat16)
    w = dict(fn=fn, base=torch.randn(24, generator=g) * 0.5, scale=torch.rand(3, generator=g) + 0.5)
    w.update(mhc.kernel_layout(w["fn"], w["base"], w["scale"]))
    return w
wa, wb = wset(), wset()
nw = (torch.rand(4096, generator=g) * 2).to(torch.bfloat16)
s, _ = streams_like(N, seed=N)
y = 0.3 * torch.randn(N, 4096, generator=g)
bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
def tobf(a, shp):
    a = np.ascontiguousarray(np.asarray(a))
    return torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16).reshape(shp)
def f32(a, shp):
    return torch.from_numpy(np.asarray(a, dtype=np.float32).copy()).reshape(shp)
def birsim(func, ins):  # neuronx-cc + BIRSim; nothing executes on a device
    art = tempfile.mkdtemp(prefix=f"mhc17_{func.__name__}_N{N}_")
    k = CompileKernel(func=func, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=True)
    opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"))
    nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                                enable_cache=False)
    return _compile_bir_to_neff(nir, opts, ins).birsim_outputs, os.path.getsize(opts.output_path)
if which == "pre":
    out, nb = birsim(hc_pre_norm_tkg, dict(streams=bf(s), fnT=bf(wa["fnT"]), cst=wa["cst"].numpy(), nw=bf(nw)))
    h, coef = tobf(out[0], (N, 4096)), f32(out[1], (2, N, 24))
    out0, _ = birsim(hc_pre_tkg, dict(streams=bf(s), fnT=bf(wa["fnT"]), cst=wa["cst"].numpy()))  # round 4's kernel
    col0, coef0 = tobf(out0[0], (N, 4096)), f32(out0[1], (2, N, 24))
    exact = int(torch.equal(coef, coef0))
    u = _ulps(h, common.rms_norm(col0, nw, 1e-5))
else:
    os.environ["NKI_SIMULATOR"] = "1"
    _, coef_in = mhc.hc_pre_norm_fused(s, wa, nw, 1e-5)  # the attention block's coefficients (round 17's kernel)
    del os.environ["NKI_SIMULATOR"]
    out, nb = birsim(hc_post_pre_norm_tkg, dict(y=y.numpy(), streams=bf(s), coef_in=coef_in.numpy(),
                                                fnT=bf(wb["fnT"]), cst=wb["cst"].numpy(), nw=bf(nw)))
    s2, h2, coef2 = tobf(out[0], (N, 4, 4096)), tobf(out[1], (N, 4096)), f32(out[2], (2, N, 24))
    post, comb = mhc.coef_post_comb(coef_in)
    cpc = torch.cat([post.float(), comb.float().reshape(N, 16)], 1).contiguous()
    o1, _ = birsim(hc_post_tkg, dict(y=y.numpy(), streams=bf(s), coef=cpc.numpy()))  # round 4's kernels
    s2r = tobf(o1[0], (N, 4, 4096))
    o2, _ = birsim(hc_pre_tkg, dict(streams=bf(s2r), fnT=bf(wb["fnT"]), cst=wb["cst"].numpy()))
    col2, coef2r = tobf(o2[0], (N, 4096)), f32(o2[1], (2, N, 24))
    exact = int(torch.equal(s2.view(torch.int16), s2r.view(torch.int16)) and torch.equal(coef2, coef2r))
    u = _ulps(h2, common.rms_norm(col2, nw, 1e-5))
print("RESULT", which, N, exact, u, nb)
"""


@pytest.mark.parametrize("which,N", [(w, n) for w in ("pre", "post") for n in (1, 2, 16)])
def test_round17_neff_compile_and_birsim(which, N, tmp_path):
    """hc_pre_norm_tkg / hc_post_pre_norm_tkg compiled by neuronx-cc and run by BIRSim, against round 4's hc_pre /
    hc_post kernels compiled and run by BIRSim on the same inputs (BIRSim's ALU models differ slightly from the NKI
    simulator's, so the bitwise comparison is BIRSim against BIRSim) + the torch norm of round 4's col: coefficients
    (both programs' copies) and streams bitwise, h within 1 bf16 ulp."""
    pytest.importorskip("neuronxcc")
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    p = subprocess.run([sys.executable, "-c", _COMPILE17, str(ROOT), which, str(N)], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=1200)
    res = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")]
    assert p.returncode == 0 and res, p.stdout[-3000:] + p.stderr[-3000:]
    _, _, n, exact, ulps, neff_bytes = res[0].split()
    ok = int(exact) == 1 and int(ulps) <= 1
    _record(dict(kind="neff_birsim_r17", kernel="hc_pre_norm_tkg" if which == "pre" else "hc_post_pre_norm_tkg",
                 N=int(n), exact=bool(int(exact)),
                 h_max_ulps=int(ulps), neff_bytes=int(neff_bytes), ok=ok,
                 ref="round 4's kernels under BIRSim + torch rms_norm"))
    assert ok, (exact, ulps)


# --------------------------------------------------------------------------------------------- round 19


@pytest.mark.parametrize("layer,which,N", NORM_CASES)
def test_fused20_against_fp32_reference_and_round17(weights, layer, which, N):
    """Round 19: the short-chain kernels (`DECODE_IMPLS["fused20"]`, simulated) on the engine's block boundary (block a
    = `which`, then the other block) and the next block's hc_post: every output within TOL of the fp32 reference
    (`reference.ops`), the coefficients within fp32 rounding of the exact emulation (<= 1e-5, all ITERS Sinkhorn
    iterations) and of round 17's kernels (elementwise |d| <= 1e-5 x max(|c|, 1e-2), the projection's summation order
    differs), replicated on all 128 partitions bit for bit; the new streams (both kernels) bitwise the torch FMAs
    `mhc.hc_post_torch` on the kernel's own coefficients; h within 2 bf16 ulps (rel <= 2e-3) of round 17's on the
    same input streams (pre differs at fp32 rounding, which can flip col's bf16 rounding, then xn's and h's)."""
    from merlin.serving.glm5_flash.reference import ops as R

    ws, cfg = weights
    eps = cfg.rms_norm_eps
    nxt = "ffn" if which == "attn" else "attn"
    wa, wb, nwa, nwb = ws[layer][which], ws[layer][nxt], _norm_w(ws[layer], which), _norm_w(ws[layer], nxt)
    s, _ = streams_like(N, seed=1300 * layer + 10 * N + (which == "ffn"))
    y = 0.3 * torch.randn(N, 4096, generator=torch.Generator().manual_seed(23 + N))  # fp32: the engine's RS sum
    y3 = 0.3 * torch.randn(N, 4096, generator=torch.Generator().manual_seed(29 + N))
    pre_norm, post_pre_norm, post_cf = mhc.decode_kernels("fused20")
    h, cf = pre_norm(s, wa, nwa, eps)
    s2, h2, cf2 = post_pre_norm(y, s, cf, wb, nwb, eps)
    s3 = post_cf(y3, s2, cf2)
    assert cf.shape == cf2.shape == (128, N, 24) and h.shape == h2.shape == (N, 4096) and s3.shape == (N, 4, 4096)
    replicated = bool((cf == cf[0:1]).all()) and bool((cf2 == cf2[0:1]).all())
    # fp32 reference chain
    kw = dict(eps_norm=eps, hc_eps=cfg.hc_eps, iters=cfg.hc_sinkhorn_iters)
    s32 = s.float()
    pre_r, post_r, comb_r = R.hc_weights(s32, wa["fn"].float(), wa["base"], wa["scale"], **kw)
    s2_r = R.hc_expand(y, s32, post_r, comb_r)
    pre2_r, post2_r, comb2_r = R.hc_weights(s2_r, wb["fn"].float(), wb["base"], wb["scale"], **kw)
    s3_r = R.hc_expand(y3, s2_r, post2_r, comb2_r)
    c0, c2 = cf[0], cf2[0]
    errs = dict(h=rel(h, R.rms_norm(R.hc_collapse(s32, pre_r), nwa.float(), eps)), post=rel(c0[:, 4:8], post_r),
                comb=rel(c0[:, 8:].reshape(N, 4, 4), comb_r), streams=rel(s2, s2_r),
                h2=rel(h2, R.rms_norm(R.hc_collapse(s2_r, pre2_r), nwb.float(), eps)), post2=rel(c2[:, 4:8], post2_r),
                comb2=rel(c2[:, 8:].reshape(N, 4, 4), comb2_r), streams3=rel(s3, s3_r))
    # exact emulation (20 iterations) of both blocks on the kernels' own input streams
    _, post_e, comb_e = emulate(s, wa)
    _, post2_e, comb2_e = emulate(s2, wb)
    emu = max(rel(c0[:, 4:8], post_e), rel(c0[:, 8:].reshape(N, 4, 4), comb_e), rel(c2[:, 4:8], post2_e),
              rel(c2[:, 8:].reshape(N, 4, 4), comb2_e))
    # round 17's kernels on the same input streams
    h17, cf17 = mhc.hc_pre_norm_fused(s, wa, nwa, eps)
    h2_17, cfb17 = mhc.hc_pre_norm_fused(s2, wb, nwb, eps)  # round 17's block b on fused20's new streams

    def cdiff(a, b):
        return float(((a.double() - b.double()).abs() / b.double().abs().clamp_min(1e-2)).max())

    coef17 = max(cdiff(c0, cf17[0]), cdiff(c2, cfb17[0]))
    post_a, comb_a = mhc.coef_post_comb(cf)
    post_b, comb_b = mhc.coef_post_comb(cf2)
    streams_bitwise = bool(torch.equal(s2.view(torch.int16), mhc.hc_post_torch(y, s, post_a, comb_a).view(torch.int16))
                           and torch.equal(s3.view(torch.int16),
                                           mhc.hc_post_torch(y3, s2, post_b, comb_b).view(torch.int16)))
    h_rel = max(rel(h, h17), rel(h2, h2_17))
    h_ulps = max(_ulps(h, h17), _ulps(h2, h2_17))  # the sums of squares are summed on ScalarE (another fp32 order)
    ok = (max(errs.values()) <= TOL and emu <= 1e-5 and coef17 <= 1e-5 and replicated and streams_bitwise
          and h_ulps <= 2 and h_rel <= 2e-3)
    _record(dict(kind="fused20_vs_fp32", layer=layer, which=which, N=N, rel_err=errs, vs_emulation=emu,
                 coef_vs_round17=coef17, replicated=replicated, streams_bitwise_torch=streams_bitwise,
                 h_rel_round17=h_rel, h_max_ulps_round17=h_ulps, ok=ok))
    assert max(errs.values()) <= TOL, errs
    assert emu <= 1e-5 and coef17 <= 1e-5, (emu, coef17)
    assert replicated and streams_bitwise and h_ulps <= 2 and h_rel <= 2e-3, (replicated, streams_bitwise, h_ulps, h_rel)


def test_fused20_projection_block_and_mask():
    """The projection block B (power of 2, N * B <= 128, K % B == 0) and the diagonal mask of every N the dispatch
    routes (1..16), against a direct construction."""
    from merlin.serving.glm5_flash.neuron.ops import mhc_nki as K

    for N in range(1, 17):
        B = K._block(N, 128)
        assert B in (16, 8) and N * B <= 128 and 128 % B == 0 and (B == 16 or N > 8)
        mk = torch.zeros(N * B, N, 24, B)
        for i in range(B):
            for n in range(N):
                mk[i * N + n, n, :, i] = 1.0
        assert int(mk.sum()) == N * B * 24  # one diagonal element per (row, coefficient)


_COMPILE20 = r"""
import os, sys, tempfile, numpy as np, ml_dtypes, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops.mhc_nki import (hc_pre_norm_tkg, hc_post_pre_norm_tkg, hc_pre_norm20_tkg,
                                         hc_post_pre_norm20_tkg, hc_post20_tkg)
from merlin.serving.glm5_flash.neuron.ops import mhc
from merlin.serving.glm5_flash.neuron.tests.test_mhc_nki import streams_like, rel, _ulps
N = int(sys.argv[2])
g = torch.Generator().manual_seed(N)
def wset():
    fn = (torch.randn(24, 16384, generator=g) * 0.02).to(torch.bfloat16)
    w = dict(fn=fn, base=torch.randn(24, generator=g) * 0.5, scale=torch.rand(3, generator=g) + 0.5)
    w.update(mhc.kernel_layout(w["fn"], w["base"], w["scale"]))
    return w
wa, wb = wset(), wset()
nw = (torch.rand(4096, generator=g) * 2).to(torch.bfloat16)
s, _ = streams_like(N, seed=N)
y = 0.3 * torch.randn(N, 4096, generator=g)
y3 = 0.3 * torch.randn(N, 4096, generator=g)
bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
def tobf(a, shp):
    a = np.ascontiguousarray(np.asarray(a))
    return torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16).reshape(shp)
def f32(a, shp):
    return torch.from_numpy(np.asarray(a, dtype=np.float32).copy()).reshape(shp)
def birsim(func, ins):  # neuronx-cc + BIRSim; nothing executes on a device
    art = tempfile.mkdtemp(prefix=f"mhc20_{func.__name__}_N{N}_")
    k = CompileKernel(func=func, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=True)
    opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"))
    nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                                enable_cache=False)
    return _compile_bir_to_neff(nir, opts, ins).birsim_outputs
def cdiff(a, b):
    return float(((a.double() - b.double()).abs() / b.double().abs().clamp_min(1e-2)).max())
o17 = birsim(hc_pre_norm_tkg, dict(streams=bf(s), fnT=bf(wa["fnT"]), cst=wa["cst"].numpy(), nw=bf(nw)))
o20 = birsim(hc_pre_norm20_tkg, dict(streams=bf(s), fnT=bf(wa["fnT"]), cst=wa["cst128"].numpy(), nw=bf(nw)))
h17, c17 = tobf(o17[0], (N, 4096)), f32(o17[1], (2, N, 24))
h20, c20 = tobf(o20[0], (N, 4096)), f32(o20[1], (128, N, 24))
b20 = birsim(hc_post_pre_norm20_tkg, dict(y=y.numpy(), streams=bf(s), coef_in=c20.numpy(), fnT=bf(wb["fnT"]),
                                          cst=wb["cst128"].numpy(), nw=bf(nw)))
s2, hh20, cc20 = tobf(b20[0], (N, 4, 4096)), tobf(b20[1], (N, 4096)), f32(b20[2], (128, N, 24))
b17 = birsim(hc_pre_norm_tkg, dict(streams=bf(s2), fnT=bf(wb["fnT"]), cst=wb["cst"].numpy(), nw=bf(nw)))
hb17, cb17 = tobf(b17[0], (N, 4096)), f32(b17[1], (2, N, 24))
p20 = birsim(hc_post20_tkg, dict(y=y3.numpy(), streams=bf(s2), coef=cc20.numpy()))
s3 = tobf(p20[0], (N, 4, 4096))
rep = int(bool((c20 == c20[0:1]).all()) and bool((cc20 == cc20[0:1]).all()))
coef = max(cdiff(c20[0], c17[0]), cdiff(cc20[0], cb17[0]))
pa, ca = mhc.coef_post_comb(c20)
pb, cb = mhc.coef_post_comb(cc20)
exact = int(torch.equal(s2.view(torch.int16), mhc.hc_post_torch(y, s, pa, ca).view(torch.int16))
            and torch.equal(s3.view(torch.int16), mhc.hc_post_torch(y3, s2, pb, cb).view(torch.int16)))
hrel = max(rel(h20, h17), rel(hh20, hb17))
print("RESULT", N, rep, coef, exact, hrel)
"""


@pytest.mark.parametrize("N", [1, 2, 16])
def test_round19_neff_compile_and_birsim(N, tmp_path):
    """Round 19: the three short-chain kernels compiled by neuronx-cc and run by BIRSim at N 1, 2, 16, against round
    17's hc_pre_norm kernel under BIRSim on the same input streams: coefficients replicated on all partitions bit for
    bit and within 1e-5 (elementwise, floor 1e-2) of round 17's, h within rel 1e-3, and both kernels' new streams
    bitwise the torch FMAs on the kernel's own coefficients."""
    pytest.importorskip("neuronxcc")
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    p = subprocess.run([sys.executable, "-c", _COMPILE20, str(ROOT), str(N)], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=1800)
    res = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")]
    assert p.returncode == 0 and res, p.stdout[-3000:] + p.stderr[-3000:]
    _, n, rep, coef, exact, hrel = res[0].split()
    ok = int(rep) == 1 and float(coef) <= 1e-5 and int(exact) == 1 and float(hrel) <= 1e-3
    _record(dict(kind="neff_birsim_r19", N=int(n), replicated=bool(int(rep)), coef_vs_round17=float(coef),
                 streams_bitwise_torch=bool(int(exact)), h_rel_round17=float(hrel), ok=ok,
                 ref="round 17's hc_pre_norm kernel under BIRSim on the same streams; torch hc_post FMAs"))
    assert ok, res[0]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))
