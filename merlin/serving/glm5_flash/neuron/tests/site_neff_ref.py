"""glm-agentx-uc-c32 plan 40 step 1 (CPU, calibration only): neuronx-cc perf-sim spans of today's level-2 site kernels
at the 24-row site's shapes (the select call with the scores at B 16 (4 requests) and B 8 (2), the merge at B 16 / 8,
the 64-head attention at B 4), the sum the one-program site replaces.

    python3 -m merlin.serving.glm5_flash.neuron.tests.site_neff_ref C
"""

from __future__ import annotations

import glob
import json
import os
import sys
import tempfile
import time
from dataclasses import replace

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.pop("NKI_SIMULATOR", None)
os.environ.setdefault("NKI_DISABLE_COMPILE_CACHE", "1")

import ml_dtypes  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.tests.site_neff import _union_us  # noqa: E402


def perf(name, body, ins):
    from nki.compiler.driver import _compile_bir_to_neff
    from nki.framework.compiled import CompileKernel, compile_kernel_to_nir

    art = tempfile.mkdtemp(prefix=f"ref_{name}_")
    cwd = os.getcwd()
    os.chdir(art)
    open(os.path.join(art, f"kw_{name}.py"), "w").write(body)
    sys.path.insert(0, art)
    mod = __import__(f"kw_{name}")
    t0 = time.time()
    k = CompileKernel(func=mod.kern, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=False)
    opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
                   neuronx_cc_backend_opts=("--enable-perf-sim",))
    nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                                enable_cache=False)
    _compile_bir_to_neff(nir, opts, ins)
    spans, engines = {}, {}
    for f in sorted(glob.glob(os.path.join(art, "perf_sim.nc0*_sg00.sg0000.Block1.json"))):
        ev = json.load(open(f))["engine_events"]
        a0 = min(e["start_ts"] for v in ev.values() for e in v)
        a1 = max(e["start_ts"] + e["duration_ns"] for v in ev.values() for e in v)
        core = os.path.basename(f).split(".")[1].split("_")[0]
        spans[core] = round((a1 - a0) / 1e3, 1)
        engines[core] = {n: dict(n=len(lst), busy_us=_union_us(lst)) for n, lst in ev.items()}
    os.chdir(cwd)
    r = dict(name=name, span_us=spans, engines=engines.get("nc00"), compile_s=round(time.time() - t0, 1))
    print("RESULT", json.dumps(r), flush=True)
    return r


def main():
    C = int(sys.argv[1])
    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp_site as T

    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    q, q_idx, wts, lat, pk, base_r, start, Pl = T.case_inputs(C, 24, "base")
    base, _ = dsa.cp_split_base(base_r, T.CP)
    pbase = torch.div(base, dsa.stripe(T.CP), rounding_mode="floor") * dsa.ARENA_PAGE
    pkc = dsa.arena_pk_ctx(pk, pbase.view(6, 4)[:, 0], Pl)
    qb = q_idx.to(torch.bfloat16)
    out = {}
    for B in (16, 8):
        R = B // 4
        body = ("from merlin.serving.glm5_flash.neuron.ops.dsa_cp_select_nki import cp_local_select_qk_tkg as F\n"
                f"def kern(q, wts, pkc, base_r, start):\n    return F(q, wts, pkc, base_r, start, cp={T.CP}, debug=0)\n")
        out[f"select{B}"] = perf(f"select{B}", body, {"q": bf(qb[:B]), "wts": wts[:B].numpy(), "pkc": bf(pkc[:R]),
                                                      "base_r": base_r[:B].numpy(), "start": start[:B].numpy()})
        g = torch.randn(T.CP * B * 2 * 512)
        g.view(T.CP, B, 2, 512)[:, :, 1] = torch.randint(0, 1 << 19, (T.CP, B, 512)).float()
        body = ("from merlin.serving.glm5_flash.neuron.ops.dsa_cp_select_nki import cp_merge_select_tkg as F\n"
                f"def kern(g, base_r):\n    return F(g, base_r, cp={T.CP}, debug=0)\n")
        out[f"merge{B}"] = perf(f"merge{B}", body, {"g": g.numpy(), "base_r": base_r[:B].numpy()})
    W = T._weights()
    q_lat = torch.einsum("bhd,hdr->bhr", q, W["w_uk"]) * dsa.SCALE
    qa = torch.cat([q_lat] * T.CP, 0).view(T.CP, 24, 8, 512).permute(1, 0, 2, 3).reshape(24, 64, 512)
    latv = lat.view(lat.shape[0] // 4, 2048)
    sel = torch.randint(0, Pl, (4, 512), dtype=torch.int32)
    keep = (torch.rand(4, 512) < 0.2).float()
    body = ("from merlin.serving.glm5_flash.neuron.ops.dsa_decode_nki import dsa_decode_tkg_lse_cp as F\n"
            f"def kern(q_lat, lat_rows, sel, keep, base_r, start):\n"
            f"    return F(q_lat, lat_rows, sel, keep, base_r, start, cp={T.CP})\n")
    out["attn4"] = perf("attn4", body, {"q_lat": bf(qa[:4].contiguous()), "lat_rows": bf(latv), "sel": sel.numpy(),
                                        "keep": keep.numpy(), "base_r": base_r[:4].numpy(),
                                        "start": start[:4].numpy()})
    tot = sum(max(out[k]["span_us"].values()) for k in ("select16", "select8", "merge16", "merge8")) + 6 * max(
        out["attn4"]["span_us"].values())
    print("RESULT_SUM", json.dumps(dict(C=C, sum_24row_site_kernels_us=round(tot, 1),
                                        parts={k: max(v["span_us"].values()) for k, v in out.items()})), flush=True)


if __name__ == "__main__":
    main()
