"""CPU tests (no device) of plan 15's prefill mHC kernels `ops/mhc_prefill_nki.py` (rows on partitions, N 256 / 512
rows per rank) through their production entry points (`mhc.hc_pre_norm`, `mhc.hc_post_pre_norm`, `mhc.hc_post_cf` ->
`wrap_nki(nki.jit(...))` on the LNC2 grid) under the NKI CPU simulator, and neuronx-cc NEFF + BIRSim of the kernels.

    python3 -m pytest -q glmflash/neuron/tests/test_mhc_prefill_nki.py

(a) real layer weights (layers 3 and 44, attention + input_layernorm and FFN + post_attention_layernorm), N 256 / 512:
    - hc_pre_norm: the coefficients against an exact emulation of the stated semantics (`test_mhc_nki.emulate`: fp32
      RMS norm, bf16 mix inputs, fp32 accumulation, fp32 sigmoid / softmax / Sinkhorn) <= 1e-5, and against the fp32
      reference <= TOL; h against `common.rms_norm` of the emulated collapse <= 1e-3 and the fp32 reference <= TOL;
    - hc_post_cf (hc_post_pf and the bench variants tt / gp) with an fp32 y: bitwise `mhc.hc_post_torch` on the
      kernel's own coefficients;
    - hc_post_pre_norm: the new streams bitwise `hc_post_torch`, (h, coef) bitwise hc_pre_norm_pf on those streams;
(b) row isolation: every other row perturbed (streams, y), the kept rows' outputs bitwise unchanged; determinism: two
    calls bitwise equal;
(c) dispatch: 256 / 512 rows with the bf16 mix -> the prefill kernels, other sizes / the fp32 mix / PREFILL_IMPL
    "torch" -> the torch sequence, decode sizes -> the decode kernels; a missing kernel raises (no fallback);
(d) NEFF compile + BIRSim of the three kernels at N 256 (subprocess, NKI compile cache disabled).
One JSON row per case in logs/mhc/prefill.jsonl (or $GLM_MHC_ROWS).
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

from merlin.serving.glm5_flash.neuron.ops import common, mhc  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.test_mhc_nki import emulate, rel  # noqa: E402

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(os.environ.get("GLM_MHC_ROWS", ROOT / "logs/mhc/prefill.jsonl"))
MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
TOL = 2e-2
EPS = 1e-5


def _record(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row, test="test_mhc_prefill_nki")
    with OUT.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def bits_equal(a, b) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    v = torch.int16 if a.element_size() == 2 else torch.int32
    return bool(torch.equal(a.contiguous().view(v), b.contiguous().view(v)))


def prefill_streams(N: int, seed: int):
    """Prefill-like residual streams [N, 4, 4096] bf16 (a shared row at four scales + noise, per-row scale spread) and
    an fp32 block output y [N, 4096] (the engine's fp32 reduce-scatter sum)."""
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(N, 1, 4096, generator=g) * (0.5 + torch.rand(N, 1, 1, generator=g) * 2)
    s = base * torch.tensor([1.0, 0.7, -0.4, 1.3]).view(1, 4, 1) + 0.1 * torch.randn(N, 4, 4096, generator=g)
    return s.to(torch.bfloat16), 0.3 * torch.randn(N, 4096, generator=g)


@pytest.fixture(scope="module")
def weights():
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    from merlin.serving.glm5_flash.reference.config import TextConfig
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    cfg = TextConfig.from_model_dir(MODEL_DIR)
    ck = Checkpoint(cfg.model_dir)
    return {L: mhc.shard_hc(ck, L) for L in (3, 44)}, cfg


def _wn(ws, layer, which):
    w = ws[layer]
    return w[which], (w["in_norm"] if which == "attn" else w["post_norm"])


CASES = [(L, which, N) for L in (3, 44) for which in ("attn", "ffn") for N in (256, 512)]


@pytest.mark.parametrize("layer,which,N", CASES)
def test_pre_norm_post_and_boundary(weights, layer, which, N):
    from merlin.serving.glm5_flash.reference import ops as R

    ws, cfg = weights
    w, nw = _wn(ws, layer, which)
    s, y = prefill_streams(N, seed=100 * layer + N + (which == "ffn"))
    assert mhc.prefill_fused(N, "bf16") and not mhc.fused(N, "bf16")
    h, coef = mhc.hc_pre_norm(s, w, nw, EPS, mix_dtype="bf16")  # the prefill kernel (simulated)
    assert h.shape == (N, 4096) and h.dtype == torch.bfloat16 and coef.shape == (N, 24) and coef.dtype == torch.float32
    post, comb = mhc.coef_pf_post_comb(coef)
    h_p, coef_p = mhc.hc_pre_norm_pf(s, w, nw, EPS, variant="pipe")  # the bench-only pipelined form: bitwise
    assert bits_equal(h_p, h) and bits_equal(coef_p, coef)
    col_e, post_e, comb_e = emulate(s, w)
    s32 = s.float()
    pre_r, post_r, comb_r = R.hc_weights(s32, w["fn"].float(), w["base"], w["scale"], eps_norm=cfg.rms_norm_eps,
                                         hc_eps=cfg.hc_eps, iters=cfg.hc_sinkhorn_iters)
    h_r = R.rms_norm(R.hc_collapse(s32, pre_r), nw.float(), cfg.rms_norm_eps)
    pre_k = coef[:, 0:4]
    emu = dict(post=rel(post, post_e), comb=rel(comb, comb_e), h=rel(h, common.rms_norm(col_e, nw, EPS)))
    ref = dict(pre=rel(pre_k, pre_r), post=rel(post, post_r), comb=rel(comb, comb_r), h=rel(h, h_r))
    # the torch path today (bf16-rounded mix) for the record
    col_b, post_b, comb_b = mhc.hc_pre_torch(s, w, mix_dtype="bf16")
    torch_bf16 = dict(post=rel(post_b, post_r), comb=rel(comb_b, comb_r))

    # hc_post_cf (the kernel) and the bench variants: bitwise the torch FMAs on the same coefficients
    ref_post = mhc.hc_post_torch(y, s, post, comb)
    post_bits = {v: bits_equal(mhc.hc_post_pf(y, s, coef, v), ref_post) for v in ("stt", "tt", "gp")}
    post_bits["hc_post_cf"] = bits_equal(mhc.hc_post_cf(y, s, coef), ref_post)

    # the boundary: hc_post + hc_pre_norm of the new streams in one kernel
    s2, h2, coef2 = mhc.hc_post_pre_norm(y, s, coef, w, nw, EPS, mix_dtype="bf16")
    h2b, coef2b = mhc.hc_pre_norm_pf(s2, w, nw, EPS)
    boundary = dict(streams=bits_equal(s2, ref_post), h=bits_equal(h2, h2b), coef=bits_equal(coef2, coef2b))
    ok = (emu["post"] <= 1e-5 and emu["comb"] <= 1e-5 and emu["h"] <= 1e-3 and max(ref.values()) <= TOL
          and all(post_bits.values()) and all(boundary.values()))
    _record(dict(kind="pf_numerics", layer=layer, which=which, N=N, vs_emulation=emu, vs_fp32=ref,
                 torch_bf16_path_vs_fp32=torch_bf16, post_bitwise=post_bits, boundary_bitwise=boundary, ok=ok))
    assert emu["post"] <= 1e-5 and emu["comb"] <= 1e-5 and emu["h"] <= 1e-3, emu
    assert max(ref.values()) <= TOL, ref
    assert all(post_bits.values()), post_bits
    assert all(boundary.values()), boundary


def test_row_isolation_and_determinism(weights):
    ws, _ = weights
    w, nw = _wn(ws, 3, "attn")
    N = 512
    s, y = prefill_streams(N, seed=5)
    keep = torch.zeros(N, dtype=torch.bool)
    keep[::3] = True  # rows of both programs and every tile
    s_p, y_p = prefill_streams(N, seed=6)
    s_o = torch.where(keep.view(N, 1, 1), s, s_p)
    y_o = torch.where(keep.view(N, 1), y, y_p * 3)
    h, coef = mhc.hc_pre_norm_pf(s, w, nw)
    h_o, coef_o = mhc.hc_pre_norm_pf(s_o, w, nw)
    h_2, coef_2 = mhc.hc_pre_norm_pf(s, w, nw)
    out = mhc.hc_post_pre_norm_pf(y, s, coef, w, nw)
    out_o = mhc.hc_post_pre_norm_pf(y_o, s_o, coef_o, w, nw)
    out_2 = mhc.hc_post_pre_norm_pf(y, s, coef, w, nw)
    p = mhc.hc_post_pf(y, s, coef)
    p_o = mhc.hc_post_pf(y_o, s_o, coef_o)
    iso = dict(h=bits_equal(h[keep], h_o[keep]), coef=bits_equal(coef[keep], coef_o[keep]),
               boundary=all(bits_equal(a[keep], b[keep]) for a, b in zip(out, out_o)),
               post=bits_equal(p[keep], p_o[keep]))
    det = dict(pre=bits_equal(h, h_2) and bits_equal(coef, coef_2), boundary=all(bits_equal(a, b) for a, b in
                                                                                  zip(out, out_2)))
    changed = not bits_equal(h, h_o)  # the perturbation reached the other rows
    _record(dict(kind="pf_isolation_determinism", N=N, isolation=iso, determinism=det, others_changed=changed,
                 ok=all(iso.values()) and all(det.values()) and changed))
    assert all(iso.values()) and all(det.values()) and changed, (iso, det, changed)


def test_dispatch_static_and_without_fallback(monkeypatch):
    calls = []
    monkeypatch.setattr(mhc, "hc_pre_norm_pf", lambda s, w, nw, eps=1e-5: calls.append(("pre_pf", s.shape[0])) or
                        ("h", torch.zeros(s.shape[0], 24)))
    monkeypatch.setattr(mhc, "hc_post_pre_norm_pf", lambda y, s, cf, w, nw, eps=1e-5: calls.append(
        ("boundary_pf", s.shape[0])) or "pf")
    monkeypatch.setattr(mhc, "hc_post_pf", lambda y, s, cf, variant="stt": calls.append(("post_pf", s.shape[0]))
                        or "pf")
    monkeypatch.setattr(mhc, "hc_pre_torch", lambda s, w, **kw: calls.append(("pre_torch", s.shape[0])) or
                        (torch.zeros(s.shape[0], 8), "p", "c"))
    monkeypatch.setattr(common, "rms_norm", lambda x, w, eps: x)
    monkeypatch.setattr(mhc, "hc_post_torch", lambda y, s, p, c: calls.append(("post_torch", s.shape[0])) or "torch")
    for N in (256, 512, 1024):  # i15 plan 41: + 1024 (the 8192-row chunk at tp 8)
        h, cf = mhc.hc_pre_norm(torch.zeros(N, 4, 8), {}, None, 1e-5, mix_dtype="bf16")
        assert cf.shape == (N, 24)
        assert mhc.hc_post_pre_norm(None, torch.zeros(N, 4, 8), cf, {}, None, 1e-5, mix_dtype="bf16") == "pf"
        assert mhc.hc_post_cf(None, torch.zeros(N, 4, 8), cf) == "pf"
    assert calls == [("pre_pf", 256), ("boundary_pf", 256), ("post_pf", 256), ("pre_pf", 512), ("boundary_pf", 512),
                     ("post_pf", 512), ("pre_pf", 1024), ("boundary_pf", 1024), ("post_pf", 1024)]
    calls.clear()
    for N, mix in ((128, "bf16"), (384, "bf16"), (2048, "bf16"), (512, "fp32")):  # torch sequence
        h, cf = mhc.hc_pre_norm(torch.zeros(N, 4, 8), {}, None, 1e-5, mix_dtype=mix)
        assert cf == ("p", "c")
        assert mhc.hc_post_cf(None, torch.zeros(N, 4, 8), cf) == "torch"
    assert calls == [("pre_torch", 128), ("post_torch", 128), ("pre_torch", 384), ("post_torch", 384),
                     ("pre_torch", 2048), ("post_torch", 2048), ("pre_torch", 512), ("post_torch", 512)]
    assert [mhc.prefill_fused(n) for n in (16, 128, 256, 384, 512, 768, 1024, 1280, 2048)] == [
        False, False, True, False, True, True, True, False, False]
    monkeypatch.setattr(mhc, "PREFILL_IMPL", "torch")  # the named control
    assert not mhc.prefill_fused(512)
    calls.clear()
    mhc.hc_pre_norm(torch.zeros(512, 4, 8), {}, None, 1e-5, mix_dtype="bf16")
    assert calls == [("pre_torch", 512)]
    monkeypatch.undo()
    for k in ("_PRE_NORM_PF_K", "_PRE_NORM_PF2_K", "_POST_PRE_NORM_PF_K", "_POST_PF_K"):
        monkeypatch.setattr(mhc, k, None)
    z = torch.zeros(256, 4, 4096, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        mhc.hc_pre_norm(z, {}, torch.zeros(4096), 1e-5, mix_dtype="bf16")
    with pytest.raises(RuntimeError):
        mhc.hc_post_cf(torch.zeros(256, 4096), z, torch.zeros(256, 24))
    with pytest.raises(ValueError):
        mhc.hc_pre_norm_pf(z, {}, torch.zeros(4096), eps=1e-6)


_COMPILE = r"""
import os, sys, tempfile, numpy as np, ml_dtypes, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops import mhc_prefill_nki as K
from merlin.serving.glm5_flash.neuron.ops import mhc
from merlin.serving.glm5_flash.neuron.tests.test_mhc_nki import emulate, rel
from merlin.serving.glm5_flash.neuron.tests.test_mhc_prefill_nki import prefill_streams
which, N = sys.argv[2], int(sys.argv[3])
g = torch.Generator().manual_seed(N)
fn = (torch.randn(24, 16384, generator=g) * 0.02).to(torch.bfloat16)
w = dict(fn=fn, base=torch.randn(24, generator=g) * 0.5, scale=torch.rand(3, generator=g) + 0.5)
w.update(mhc.kernel_layout(w["fn"], w["base"], w["scale"]))
nw = (1 + 0.1 * torch.randn(4096, generator=g)).to(torch.bfloat16)
s, y = prefill_streams(N, seed=N)
bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
def tobf(a):
    a = np.ascontiguousarray(np.asarray(a))
    return torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16)
f32 = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32).copy())
_, post_e, comb_e = emulate(s, w)
coef_e = torch.cat([torch.zeros(N, 4), post_e, comb_e.reshape(N, 16)], 1).float()
if which in ("pre", "pre2"):
    func, ins = K.hc_pre_norm_pf if which == "pre" else K.hc_pre_norm_pf2, dict(streams=bf(s), fnT=bf(w["fnT"]), cst=w["cst128"].numpy(), nw=bf(nw))
elif which == "post":
    func, ins = K.hc_post_pf, dict(y=y.numpy(), streams=bf(s), coef=coef_e.numpy())
else:
    func, ins = K.hc_post_pre_norm_pf, dict(y=y.numpy(), streams=bf(s), coef_in=coef_e.numpy(), fnT=bf(w["fnT"]),
                                            cst=w["cst128"].numpy(), nw=bf(nw))
art = tempfile.mkdtemp(prefix=f"mhcpf_{which}_N{N}_")
k = CompileKernel(func=func, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=True)
opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"))
nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                            enable_cache=False)
out = _compile_bir_to_neff(nir, opts, ins).birsim_outputs  # neuronx-cc + BIRSim; nothing executes on a device
ref_post = mhc.hc_post_torch(y, s, post_e, comb_e)
if which in ("pre", "pre2"):  # the activation tables (sigmoid / exp / square) are the hardware's: within 1e-4 of the emulation
    coef = f32(out[1]).reshape(N, 24)
    err = max(rel(coef[:, 4:8], post_e), rel(coef[:, 8:].reshape(N, 4, 4), comb_e))
    sim_h, sim_coef = mhc.hc_pre_norm_pf(s, w, nw)
    exact = int(rel(tobf(out[0]).reshape(N, 4096), sim_h) <= 1e-3)
elif which == "post":
    o = tobf(out[0]).reshape(N, 4, 4096)
    err, exact = rel(o, ref_post), int(torch.equal(o, ref_post))
else:  # the new streams bitwise hc_post_torch, the FFN block's coefficients within 1e-4 of the emulation
    o = tobf(out[0]).reshape(N, 4, 4096)
    coef = f32(out[2]).reshape(N, 24)
    _, p2, c2 = emulate(ref_post, w)
    err = max(rel(coef[:, 4:8], p2), rel(coef[:, 8:].reshape(N, 4, 4), c2))
    exact = int(torch.equal(o, ref_post))
print("RESULT", which, N, err, exact, os.path.getsize(opts.output_path))
"""


@pytest.mark.parametrize("which,N", [("pre", 256), ("post", 256), ("boundary", 256), ("pre2", 512),
                                     ("pre2", 1024), ("post", 1024), ("boundary", 1024)])  # i15 plan 41: N 1024
def test_neff_compile_and_birsim(which, N, tmp_path):
    """BIRSim of the compiled NEFF: post and the boundary's new streams bitwise hc_post_torch; the coefficients within
    1e-4 of the exact emulation (BIRSim models the hardware activation tables); pre's h within 1e-3 of the
    simulator's."""
    pytest.importorskip("neuronxcc")
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path), PYTHONPATH=str(ROOT))
    env.pop("NKI_SIMULATOR", None)
    p = subprocess.run([sys.executable, "-c", _COMPILE, str(ROOT), which, str(N)], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=2400)
    res = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")]
    assert p.returncode == 0 and res, p.stdout[-3000:] + p.stderr[-3000:]
    _, _, n, err, exact, neff_bytes = res[0].split()
    err, exact = float(err), int(exact)
    ok = exact == 1 and (err == 0.0 if which == "post" else err <= 1e-4)
    _record(dict(kind="pf_neff_birsim", kernel=which, N=int(n), rel_err=err, exact=bool(exact),
                 neff_bytes=int(neff_bytes), ok=ok))
    assert ok, (err, exact)


# ------------------------------------------------------------------------------------- the startup self-test (CPU)


def test_selftest_case_registered_and_passes(weights):
    """`selftest_mhc_prefill` (registered by selftest.py's appended line): codes 90-92 (every other code kept), the two
    cases pass under the simulator (compile_fn identity) on layer 3's weights; faults in the production outputs are
    caught; run_engine runs them after the other device cases (and not with the stub engine)."""
    from types import SimpleNamespace

    from merlin.serving.glm5_flash.service import selftest as S
    from merlin.serving.glm5_flash.service import selftest_mhc_prefill as P

    assert P.TEST not in S.ALL_TESTS and S.MHC_PF_TESTS == (P.TEST,)  # run by run_engine after the other cases
    assert [S.exit_code(P.TEST, k) for k in S.KINDS] == [90, 91, 92] and S.describe(91) == f"selftest {P.TEST} error"
    assert S.exit_code("dsa_prefill", "fail") == 69 and S.describe(69) == "selftest dsa_prefill fail"  # kept
    ws, cfg = weights
    eng = SimpleNamespace(cfg=cfg, dev=torch.device("cpu"), w={S.LAYER: {"hc": mhc.shard_hc(_ck(cfg), S.LAYER)}})
    logs = []
    cases = P.make_cases(S, eng, logs.append, compile_fn=lambda f: f)
    assert [c.name for c in cases] == list(P.CASE_NAMES) and all(c.test == P.TEST for c in cases)
    vals = [c.fn() for c in cases]
    _record(dict(kind="pf_selftest", values=vals, logs=logs, ok=max(vals) <= S.TOL))
    assert max(vals) <= S.TOL, (vals, logs)
    # faults: corrupted streams / coefficients from the production region must score inf
    N = P.N_ROWS
    streams, y = P.case_inputs(N, seed=21000)
    _, y3 = P.case_inputs(N, seed=22000)
    w, hcw = eng.w[S.LAYER]["hc"], ws[S.LAYER]
    o = list(P._pf_region(streams, y, y3, w["attn"], w["in_norm"], w["ffn"], w["post_norm"]))
    ref = P._torch_region(streams, y, y3, o[1], o[2], o[4], w["attn"], w["in_norm"], w["ffn"], w["post_norm"])
    args = (streams, y, y3, hcw["attn"], hcw["in_norm"], hcw["ffn"], hcw["post_norm"])
    assert P.check(*args, o, ref)[0] <= S.TOL
    bad_s = list(o)
    bad_s[2] = o[2].clone()
    bad_s[2][7, 1, 100] = bad_s[2][7, 1, 100] * 1.5 + 0.1
    bad_c = list(o)
    bad_c[4] = o[4].clone()
    bad_c[4][300, 5] *= 1.2  # post2[300, 1]
    bad_h = list(o)
    bad_h[0] = torch.roll(o[0], 1, dims=1)
    assert P.check(*args, bad_s, ref)[0] == float("inf")
    assert P.check(*args, bad_c, ref)[0] == float("inf")
    assert P.check(*args, bad_h, ref)[0] == float("inf")
    # run_engine: the other cases, then this test's (a passing stand-in for the other cases)
    seen = []
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(S, "device_cases", lambda *a, **k: [S.Case("x", "moe_m32", lambda: seen.append("x") or 0.0)])
        mp.setattr(P, "make_cases", lambda S_, e, log, cf: [S.Case(n, P.TEST, lambda n=n: seen.append(n) or 0.0)
                                                             for n in P.CASE_NAMES])
        out = S.run_engine(eng, 0, 32, logs.append)
        assert seen == ["x", *P.CASE_NAMES] and [r["name"] for r in out] == seen
        seen.clear()
        S.run_engine(eng, 0, 32, logs.append, stub=True)
        assert P.CASE_NAMES[0] not in seen  # the stub engine runs the stub cases only
    finally:
        mp.undo()


def _ck(cfg):
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    return Checkpoint(cfg.model_dir)
