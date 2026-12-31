"""glm-agentx-uc-c32 plan 40 step 1 (CPU): BIRSim equivalence of the one-program site and today's level-2 kernels.
Every kernel compiled by neuronx-cc and run by BIRSim (the compiled instructions' semantics, closer to the device
than the NKI simulator): the site (debug=1: o_lat, stats, sel, keep, cand, scores) against, on the same inputs, the
level-2 select call per <= 16-row chunk (debug=1: sel, cand, scores; on `arena_pk_ctx`'s page gather), the merge call
per chunk on the stand-in all-gather of the site's candidates, and the 64-head attention per 4 rows on the site's
(sel, keep): every output bit for bit.

    python3 -m merlin.serving.glm5_flash.neuron.tests.site_birsim_eq B C [kind] [pipe | cc<chunk>w<world>]

Plan 40 step 2: `cc<chunk>w<world>` runs the served gather form (`cp_site_cc_chunk_tkg`: the candidates' TP all-gather
in the kernel, `chunk` request groups per collective, replica groups of 8 contiguous ranks of `world`). BIRSim runs one
rank, every rank of its group holding the same inputs, so the collective's result is this rank's candidates in every
rank slot: the stand-in the reference merge reads (`torch.cat([cand] * cp)`).
"""

from __future__ import annotations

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
import numpy as np  # noqa: E402
import torch  # noqa: E402

_N = [0]


def birsim(body, ins, outs_spec):
    """Compile `body` (defines kern(**ins)) with BIRSim; -> the outputs as torch tensors per outs_spec [(dtype,
    shape)]."""
    from nki.compiler.driver import _compile_bir_to_neff
    from nki.framework.compiled import CompileKernel, compile_kernel_to_nir

    _N[0] += 1
    art = tempfile.mkdtemp(prefix=f"beq{_N[0]}_")
    cwd = os.getcwd()
    os.chdir(art)
    name = f"kw_beq{_N[0]}"
    open(os.path.join(art, f"{name}.py"), "w").write(body)
    sys.path.insert(0, art)
    mod = __import__(name)
    k = CompileKernel(func=mod.kern, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=True)
    opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"))
    nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                                enable_cache=False)
    compiled = _compile_bir_to_neff(nir, opts, ins)
    os.chdir(cwd)
    res = []
    for o, (dt, shape) in zip(compiled.birsim_outputs, outs_spec):
        npdt = {torch.bfloat16: np.uint16, torch.float32: np.float32, torch.int32: np.int32}[dt]
        t = torch.from_numpy(np.frombuffer(np.asarray(o).tobytes(), dtype=npdt).copy())
        res.append((t.view(torch.bfloat16) if dt == torch.bfloat16 else t).view(*shape))
    return res


def main():
    B, C = int(sys.argv[1]), int(sys.argv[2])
    kind = sys.argv[3] if len(sys.argv) > 3 else "base"
    which = sys.argv[4] if len(sys.argv) > 4 else "pipe"
    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp_site as T

    CP, N = T.CP, T.N
    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    q, q_idx, wts, lat, pk, base_r, start, Pl = T.case_inputs(C, B, kind)
    W = T._weights()
    Hl = q.shape[1]
    q_lat = torch.einsum("bhd,hdr->bhr", q, W["w_uk"]) * dsa.SCALE
    qa = torch.cat([q_lat] * CP, 0).view(CP, B, Hl, 512).permute(1, 0, 2, 3).reshape(B, CP * Hl, 512).contiguous()
    latv = lat.view(lat.shape[0] // 4, 2048)
    qb = q_idx.to(torch.bfloat16)
    t0 = time.time()
    fn, extra = "cp_site_tkg", ""
    if which.startswith("cc"):  # plan 40 step 2: the in-kernel TP all-gather
        ch, _, wd = which[2:].partition("w")
        fn, extra = "cp_site_cc_chunk_tkg", f", world={int(wd or 32)}, chunk={int(ch or 1)}"
    body = (f"from merlin.serving.glm5_flash.neuron.ops.dsa_cp_site_nki import {fn} as F\n"
            "def kern(q_idx, wts, pk_rows, base_r, start, qa, lat_rows):\n"
            f"    return F(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp={CP}, n={N}, Pl={Pl}{extra}, "
            "debug=1)\n")
    o_lat, stats, sel, keep, cand, sc = birsim(
        body, {"q_idx": bf(qb), "wts": wts.numpy(), "pk_rows": bf(pk.view(-1, 4096)), "base_r": base_r.numpy(),
               "start": start.numpy(), "qa": bf(qa), "lat_rows": bf(latv)},
        [(torch.bfloat16, (B, 64, 512)), (torch.float32, (2, B * 64)), (torch.int32, (B, 512)),
         (torch.float32, (B, 512)), (torch.float32, (B, 2, 512)), (torch.float32, (B, Pl))])
    t1 = time.time()
    # today's kernels, chunk by chunk, on the same inputs (the page gather; the stand-in all-gather of the site's cand)
    base, _ = dsa.cp_split_base(base_r, CP)
    pbase = torch.div(base, dsa.stripe(CP), rounding_mode="floor") * dsa.ARENA_PAGE
    pkc = dsa.arena_pk_ctx(pk, pbase.view(B // N, N)[:, 0], Pl)
    g = torch.cat([cand] * CP, 0).view(CP, B, 2, 512)
    rsel, rcand, rsc, rkeep = [], [], [], []
    for i, j in dsa.cp_select_row_chunks(B):
        body = ("from merlin.serving.glm5_flash.neuron.ops.dsa_cp_select_nki import cp_local_select_qk_tkg as F\n"
                f"def kern(q, wts, pkc, base_r, start):\n    return F(q, wts, pkc, base_r, start, cp={CP}, debug=1)\n")
        s_, c_, sc_, _ = birsim(body, {"q": bf(qb[i:j]), "wts": wts[i:j].numpy(), "pkc": bf(pkc[i // N:j // N]),
                                       "base_r": base_r[i:j].numpy(), "start": start[i:j].numpy()},
                                [(torch.int32, (j - i, 512)), (torch.float32, (j - i, 2, 512)),
                                 (torch.float32, (j - i, Pl)), (torch.float32, (j - i, Pl))])
        rsel.append(s_)
        rcand.append(c_)
        rsc.append(sc_)
        body = ("from merlin.serving.glm5_flash.neuron.ops.dsa_cp_select_nki import cp_merge_select_tkg as F\n"
                f"def kern(g, base_r):\n    return F(g, base_r, cp={CP}, debug=0)\n")
        (k_,) = birsim(body, {"g": g[:, i:j].contiguous().reshape(-1).numpy(), "base_r": base_r[i:j].numpy()},
                       [(torch.float32, (j - i, 512))])
        rkeep.append(k_)
    ro, rst = [], []
    for i in range(0, B, 4):
        body = ("from merlin.serving.glm5_flash.neuron.ops.dsa_decode_nki import dsa_decode_tkg_lse_cp as F\n"
                "def kern(q_lat, lat_rows, sel, keep, base_r, start):\n"
                f"    return F(q_lat, lat_rows, sel, keep, base_r, start, cp={CP})\n")
        o_, st_ = birsim(body, {"q_lat": bf(qa[i:i + 4]), "lat_rows": bf(latv), "sel": sel[i:i + 4].numpy(),
                                "keep": keep[i:i + 4].numpy(), "base_r": base_r[i:i + 4].numpy(),
                                "start": start[i:i + 4].numpy()},
                         [(torch.bfloat16, (4, 64, 512)), (torch.float32, (2, 4 * 64))])
        ro.append(o_)
        rst.append(st_.view(2, 4, 64))
    t2 = time.time()
    res = dict(B=B, C=C, kind=kind, which=which, site_s=round(t1 - t0, 1), ref_s=round(t2 - t1, 1),
               scores=T.bits_equal(sc, torch.cat(rsc)), sel=T.bits_equal(sel, torch.cat(rsel)),
               cand=T.bits_equal(T._pz(cand), T._pz(torch.cat(rcand))), keep=T.bits_equal(keep, torch.cat(rkeep)),
               o_lat=T.bits_equal(o_lat, torch.cat(ro)), stats=T.bits_equal(stats.view(2, B, 64), torch.cat(rst, 1)),
               o_lat_ndiff=int((o_lat.view(torch.int16) != torch.cat(ro).view(torch.int16)).sum()))
    print("RESULT", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
