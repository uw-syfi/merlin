"""Plan 15: the startup self-test of the prefill mHC kernels (`ops/mhc_prefill_nki.py`), registered into
`glmflash.service.selftest` by one appended line (`install(globals())` at the end of selftest.py; safeguard 1): every
engine rank runs it at startup (`selftest.run_engine`, after the other device cases, before warm-up), on by default.

Test mhc_prefill_vs_torch (codes 90 / 91 / 92 = fail / error / timeout; a fixed base clear of every other test's codes,
so other appended tests keep theirs; ALL_TESTS and the stub engine's cases are unchanged), cases
mhc_prefill_vs_torch_n1024_attn / _ffn: N = mhc.PREFILL_MAX_N = 1024 rows per rank (i15 plan 41: the engine's prefill
rows per rank at the served 8192-token chunk, the largest the prefill kernels serve; was 512 at the 4096 chunk), layer 3's mHC weights on device (the engine's), prefill-like streams and fp32 block outputs y / y3 (the engine's fp32 reduce-scatter sums). Case _attn
runs the engine's block boundary (attention weights + input_layernorm, then FFN weights + post_attention_layernorm),
_ffn the swapped order.
  production region (`_pf_region`): mhc.hc_pre_norm -> mhc.hc_post_pre_norm -> mhc.hc_post_cf at N 1024 with the bf16
    mix, i.e. the prefill kernels (hc_pre_norm_pf, hc_post_pre_norm_pf, hc_post_pf) as the engine dispatches them;
  reference region (`_torch_region`): the compiled torch composition (today's prefill path: `mhc.hc_pre_torch` with
    the bf16 mix + `common.rms_norm`, `mhc.hc_post_torch`) on the production region's own intermediate inputs: the
    torch hc_post on the kernels' coefficients (streams2 from streams, streams3 from the kernels' streams2) and the
    torch hc_pre_norm on streams / the kernels' streams2.
Check (`check`): inf if an output is not finite, a stream element differs bit for bit from the compiled torch hc_post
on the same coefficients (streams2, streams3), a post / comb coefficient differs from the torch path's by more than
COEF_LIMIT x max(|c|, 1e-2) (the torch path rounds the mix to bf16, the kernels keep the fp32 accumulation), or h / h2
is farther than H_LIMIT (rel) from the compiled torch norm; else the max rel err against the fp32 reference
(`reference.ops`: h, post, comb, streams2, h2, post2, comb2, streams3), which passes at <= selftest.TOL (2e-2).
"""

from __future__ import annotations

TEST = "mhc_prefill_vs_torch"
TESTS = (TEST,)
CODE_BASE = 90  # fail / error / timeout = 90 / 91 / 92
N_ROWS = 1024  # mhc.PREFILL_MAX_N (i15 plan 41; was 512)
WHICH = ("attn", "ffn")
CASE_NAMES = tuple(f"{TEST}_n{N_ROWS}_{w}" for w in WHICH)
COEF_LIMIT = 2e-2  # post / comb vs the torch path (bf16-rounded mix): max |a - b| / max(|b|, 1e-2)
H_LIMIT = 1e-2  # h vs the compiled torch norm, rel (as the decode test's MHC_NORM_H_LIMIT)
EPS = 1e-5  # cfg.rms_norm_eps (the kernels are built for it)


def _pf_region(streams, y, y3, w_a, nw_a, w_b, nw_b):
    """The engine's prefill block boundary at N 1024 (the prefill kernels): (h, coef, streams2, h2, coef2, streams3)."""
    from merlin.serving.glm5_flash.neuron.ops import mhc

    h, cf = mhc.hc_pre_norm(streams, w_a, nw_a, EPS, mix_dtype="bf16")
    s2, h2, cf2 = mhc.hc_post_pre_norm(y, streams, cf, w_b, nw_b, EPS, mix_dtype="bf16")
    s3 = mhc.hc_post_cf(y3, s2, cf2)
    return h.contiguous(), cf.contiguous(), s2.contiguous(), h2.contiguous(), cf2.contiguous(), s3.contiguous()


def _torch_pre_norm(streams, w, nw):
    from merlin.serving.glm5_flash.neuron.ops import common, mhc

    col, post, comb = mhc.hc_pre_torch(streams, w, mix_dtype="bf16")
    return common.rms_norm(col, nw, EPS).contiguous(), post.contiguous(), comb.contiguous()


def _torch_region(streams, y, y3, cf, s2, cf2, w_a, nw_a, w_b, nw_b):
    """Today's torch prefill composition on the production region's intermediate inputs: (h, post, comb, streams2, h2,
    post2, comb2, streams3)."""
    from merlin.serving.glm5_flash.neuron.ops import mhc

    h, post, comb = _torch_pre_norm(streams, w_a, nw_a)
    s2_t = mhc.hc_post_torch(y, streams, *mhc.coef_pf_post_comb(cf))
    h2, post2, comb2 = _torch_pre_norm(s2, w_b, nw_b)
    s3_t = mhc.hc_post_torch(y3, s2, *mhc.coef_pf_post_comb(cf2))
    return h, post, comb, s2_t.contiguous(), h2, post2, comb2, s3_t.contiguous()


def case_inputs(N: int, seed: int):
    """Prefill-like streams [N, 4, 4096] bf16 (a shared row at four scales + noise, per-row scale spread) and an fp32
    block output y [N, 4096] (full fp32 values)."""
    import torch

    g = torch.Generator().manual_seed(seed)
    base = torch.randn(N, 1, 4096, generator=g) * (0.5 + 2 * torch.rand(N, 1, 1, generator=g))
    streams = base * torch.tensor([1.0, 0.7, -0.4, 1.3]).view(1, 4, 1) + 0.1 * torch.randn(N, 4, 4096, generator=g)
    return streams.to(torch.bfloat16), 0.3 * torch.randn(N, 4096, generator=g)


def coef_diff(a, b) -> float:
    a, b = a.double(), b.double()
    return float(((a - b).abs() / b.abs().clamp_min(1e-2)).max())


def check(streams, y, y3, wc_a, nw_a, wc_b, nw_b, pf, ref) -> tuple[float, dict]:
    """(value, detail) of one case (module docstring); pf / ref: the two regions' outputs on CPU."""
    from merlin.serving.glm5_flash.neuron.ops import mhc
    from merlin.serving.glm5_flash.reference import ops as R
    from merlin.serving.glm5_flash.service.selftest import _rel, bits_equal

    h, cf, s2, h2, cf2, s3 = pf
    h_t, p_t, c_t, s2_t, h2_t, p2_t, c2_t, s3_t = ref
    finite = all(bool(t.float().isfinite().all()) for t in pf)
    post, comb = mhc.coef_pf_post_comb(cf)
    post2, comb2 = mhc.coef_pf_post_comb(cf2)
    d = dict(finite=finite, streams_bitwise=bits_equal(s2, s2_t) and bits_equal(s3, s3_t),
             coef_vs_torch=max(coef_diff(post, p_t), coef_diff(comb, c_t), coef_diff(post2, p2_t),
                               coef_diff(comb2, c2_t)),
             h_vs_torch=_rel(h.float(), h_t.float()), h2_vs_torch=_rel(h2.float(), h2_t.float()))
    s32 = streams.float()
    kw = dict(eps_norm=EPS, hc_eps=1e-6, iters=20)
    pre_r, post_r, comb_r = R.hc_weights(s32, wc_a["fn"].float(), wc_a["base"], wc_a["scale"], **kw)
    h_r = R.rms_norm(R.hc_collapse(s32, pre_r), nw_a.float(), EPS)
    s2_r = R.hc_expand(y.float(), s32, post_r, comb_r)
    pre2_r, post2_r, comb2_r = R.hc_weights(s2_r, wc_b["fn"].float(), wc_b["base"], wc_b["scale"], **kw)
    h2_r = R.rms_norm(R.hc_collapse(s2_r, pre2_r), nw_b.float(), EPS)
    s3_r = R.hc_expand(y3.float(), s2_r, post2_r, comb2_r)
    errs = dict(h=_rel(h.float(), h_r), post=_rel(post, post_r), comb=_rel(comb, comb_r),
                streams=_rel(s2.float(), s2_r), h2=_rel(h2.float(), h2_r), post2=_rel(post2, post2_r),
                comb2=_rel(comb2, comb2_r), streams3=_rel(s3.float(), s3_r))
    d["vs_fp32"] = errs
    if not (finite and d["streams_bitwise"] and d["coef_vs_torch"] <= COEF_LIMIT and d["h_vs_torch"] <= H_LIMIT
            and d["h2_vs_torch"] <= H_LIMIT):
        return float("inf"), d
    return max(errs.values()), d


def make_cases(S, eng, log, compile_fn):
    """The test's Cases on this rank's Engine (S: the selftest module; layer S.LAYER's mHC weights on device, CPU copies
    from the checkpoint)."""
    import torch  # noqa: F401

    from merlin.serving.glm5_flash.neuron.ops import mhc
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    if compile_fn is None:
        from merlin.serving.glm5_flash.neuron import runtime as rt

        compile_fn = rt.compile
    L = S.LAYER
    w_hc = mhc.shard_hc(Checkpoint(eng.cfg.model_dir), L)  # CPU copy (replicated: every rank holds the same)
    hcd = eng.w[L]["hc"]
    dev = eng.dev
    fns = {}

    def case(which: str):
        def fn():
            a, b = ("attn", "ffn") if which == "attn" else ("ffn", "attn")
            na, nb = ("in_norm", "post_norm") if which == "attn" else ("post_norm", "in_norm")
            N = N_ROWS
            assert mhc.prefill_fused(N, "bf16"), "the prefill kernels must serve the test's rows"
            streams, y = case_inputs(N, seed=21000 + (which == "ffn"))
            _, y3 = case_inputs(N, seed=22000 + (which == "ffn"))
            for region in (_pf_region, _torch_region):
                if region not in fns:
                    fns[region] = compile_fn(region)
            sd, yd, y3d = streams.to(dev), y.to(dev), y3.to(dev)
            o = fns[_pf_region](sd, yd, y3d, hcd[a], hcd[na], hcd[b], hcd[nb])
            o_t = fns[_torch_region](sd, yd, y3d, o[1], o[2], o[4], hcd[a], hcd[na], hcd[b], hcd[nb])
            pf, ref = [t.cpu() for t in o], [t.cpu() for t in o_t]
            val, d = check(streams, y, y3, w_hc[a], w_hc[na], w_hc[b], w_hc[nb], pf, ref)
            log(f"selftest {TEST} N {N} {which} (blocks {a} -> {b}): streams bitwise the compiled torch hc_post "
                f"{d['streams_bitwise']}, coefficients vs the torch path {d['coef_vs_torch']:.2e} (<= {COEF_LIMIT:g}), "
                f"h vs the compiled torch norm rel {d['h_vs_torch']:.2e} / {d['h2_vs_torch']:.2e} (<= {H_LIMIT:g}), "
                f"finite {d['finite']}; vs fp32 " + ", ".join(f"{k} {v:.2e}" for k, v in d["vs_fp32"].items())
                + f": {val:.3e} (<= {S.TOL:g})")
            return val

        return fn

    return [S.Case(name, TEST, case(w)) for name, w in zip(CASE_NAMES, WHICH)]


def install(g: dict) -> None:
    """Register the test in the selftest module's globals `g` (called once, at the end of selftest.py): exit_code /
    describe learn its codes, and run_engine runs its cases after every other device case passed (stub engines: not
    run; ALL_TESTS / case_names / device_cases and every earlier test's code are unchanged)."""
    if g.get("MHC_PF_TESTS"):
        return
    kinds = g["KINDS"]
    orig = {k: g[k] for k in ("exit_code", "describe", "run_engine")}

    def exit_code(test: str, kind: str) -> int:
        if test in TESTS:
            return CODE_BASE + len(kinds) * TESTS.index(test) + kinds.index(kind)
        return orig["exit_code"](test, kind)

    def describe(code: int):
        k = code - CODE_BASE
        if 0 <= k < len(TESTS) * len(kinds):
            return f"selftest {TESTS[k // len(kinds)]} {kinds[k % len(kinds)]}"
        return orig["describe"](code)

    def run_engine(eng, rank: int, world: int, log, progress=None, stub: bool = False, release=None) -> list[dict]:
        import sys
        import time

        out = orig["run_engine"](eng, rank, world, log, progress, stub=stub, release=release)
        if stub:
            return out
        S = sys.modules[g["__name__"]]
        try:
            cases = make_cases(S, eng, log, None)
        except BaseException as exc:  # noqa: BLE001 - as the other tests' setup: the test's error code
            log(f"SELFTEST FAIL {TEST} setup error {type(exc).__name__}: {str(exc)[:500]}")
            S._exit(exit_code(TEST, "error"), log, True)
        t0 = time.time()
        more = S.run(cases, log, progress, release=release)
        log(f"SELFTEST {TEST}: {len(more)} cases passed in {time.time() - t0:.0f} s")
        return out + more

    exit_code.__doc__ = orig["exit_code"].__doc__
    describe.__doc__ = orig["describe"].__doc__
    run_engine.__doc__ = (orig["run_engine"].__doc__ or "") + " Plan 15: + mhc_prefill_vs_torch (2 cases, last)."
    g.update(exit_code=exit_code, describe=describe, run_engine=run_engine, MHC_PF_TESTS=TESTS,
             MHC_PF_CODE_BASE=CODE_BASE)


def main(argv=None) -> int:
    """The test's cases ON DEVICE on one core (a command job; an Engine stand-in with layer 3's mHC weights on device),
    through `selftest.run`, plus the fault check (a corrupted stream element of the production outputs must score
    inf). -> 0 when both cases pass and the fault is caught; one JSON document -> --out.

        python -m merlin.serving.glm5_flash.service.selftest_mhc_prefill [--out $VIBESYS_ARTIFACTS_DIR/selftest_mhc_prefill.json]"""
    import argparse
    import json
    import os
    from types import SimpleNamespace

    from merlin.serving.glm5_flash.neuron import runtime as rt
    from merlin.serving.glm5_flash.neuron.ops import mhc
    from merlin.serving.glm5_flash.neuron.ops.common import to_device
    from merlin.serving.glm5_flash.reference.config import TextConfig
    from merlin.serving.glm5_flash.reference.weights import Checkpoint
    from merlin.serving.glm5_flash.service import selftest as S

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/selftest"),
                                                  "selftest_mhc_prefill.json"))
    a = ap.parse_args(argv)
    cfg = TextConfig.from_model_dir()
    dev = rt.device()
    eng = SimpleNamespace(cfg=cfg, dev=dev,
                          w={S.LAYER: {"hc": to_device(mhc.shard_hc(Checkpoint(cfg.model_dir), S.LAYER), dev)}})
    lines = []

    def log(msg):
        lines.append(msg)
        print(msg, flush=True)

    recs = S.run(make_cases(S, eng, log, None), log, exit=False)
    # the fault: one stream element of the production region's streams2 changed -> inf
    hcd, w_hc = eng.w[S.LAYER]["hc"], mhc.shard_hc(Checkpoint(cfg.model_dir), S.LAYER)
    streams, y = case_inputs(N_ROWS, seed=21000)
    _, y3 = case_inputs(N_ROWS, seed=22000)
    f, f_t = rt.compile(_pf_region), rt.compile(_torch_region)
    sd, yd, y3d = streams.to(dev), y.to(dev), y3.to(dev)
    o = f(sd, yd, y3d, hcd["attn"], hcd["in_norm"], hcd["ffn"], hcd["post_norm"])
    o_t = f_t(sd, yd, y3d, o[1], o[2], o[4], hcd["attn"], hcd["in_norm"], hcd["ffn"], hcd["post_norm"])
    pf, ref = [t.cpu() for t in o], [t.cpu() for t in o_t]
    args = (streams, y, y3, w_hc["attn"], w_hc["in_norm"], w_hc["ffn"], w_hc["post_norm"])
    clean = check(*args, pf, ref)[0]
    bad = list(pf)
    bad[2] = pf[2].clone()
    bad[2][7, 1, 100] = bad[2][7, 1, 100] * 1.5 + 0.1
    fault = check(*args, bad, ref)[0]
    ok = all(r["ok"] for r in recs) and len(recs) == len(CASE_NAMES) and fault == float("inf") and clean <= S.TOL
    doc = dict(records=recs, clean_rerun=clean, fault_streams=fault, ok=ok, log=lines)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(doc, fh, indent=1, default=str)
    print("SELFTEST_MHC_PREFILL", json.dumps(dict(values=[r["rel_err"] for r in recs], clean_rerun=clean,
                                                  fault_streams=fault, ok=ok)), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    import sys

    sys.exit(main())
