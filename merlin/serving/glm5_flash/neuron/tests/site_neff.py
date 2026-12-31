"""glm-agentx-uc-c32 plan 40 step 1 (CPU): `dsa_cp_site_nki.cp_site_tkg` compiled by neuronx-cc for trn2 / LNC2 in a
fresh temp directory, optionally run by BIRSim (its outputs against the NKI simulator's run of the same kernel, bit for
bit), and the neuronx-cc perf-sim per-program span with each engine's busy time (guidance, not a device measurement).

    python3 -m merlin.serving.glm5_flash.neuron.tests.site_neff B C [pipe|serial|cc<chunk>[w<world>]] [birsim 0|1]
        [sched sc:2,se:3,at:2]

Plan 40 step 2: `cc<chunk>[w<world>]` compiles the in-kernel all-gather form (`cp_site_cc_chunk_tkg`, chunk request
groups per collective, world 32 by default). Its BIRSim o_lat / stats differ from the NKI simulator's mirror by a few
ulps in some elements, exactly as the step-1 stand-in form's do (sel / keep bitwise; BIRSim runs the compiled
instructions' arithmetic, the simulator the CPU's): the BIRSim equivalence is `site_birsim_eq.py` (BIRSim against
BIRSim of today's kernels).

`sched` overrides the module's SCHED before tracing (CPU tuning only: the committed SCHED is the one the bench runs).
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
import numpy as np  # noqa: E402
import torch  # noqa: E402


def _union_us(events):
    iv = sorted((e["start_ts"], e["start_ts"] + e["duration_ns"]) for e in events)
    tot, cs, ce = 0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None:
        tot += ce - cs
    return round(tot / 1e3, 1)


def main():
    B, C = int(sys.argv[1]), int(sys.argv[2])
    which = sys.argv[3] if len(sys.argv) > 3 else "pipe"
    birsim = len(sys.argv) > 4 and sys.argv[4] == "1"
    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.neuron.ops import dsa_cp_site_nki as SK
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp_site as T

    if len(sys.argv) > 5 and sys.argv[5]:
        SK.SCHED = {k: int(v) for k, v in (kv.split(":") for kv in sys.argv[5].split(","))}
    from nki.compiler.driver import _compile_bir_to_neff
    from nki.framework.compiled import CompileKernel, compile_kernel_to_nir

    q, q_idx, wts, lat, pk, base_r, start, Pl = T.case_inputs(C, B, "base")
    W = T._weights()
    Hl = q.shape[1]
    q_lat = torch.einsum("bhd,hdr->bhr", q, W["w_uk"]) * dsa.SCALE
    qa = torch.cat([q_lat] * T.CP, 0).view(T.CP, B, Hl, dsa.KV_LORA).permute(1, 0, 2, 3).reshape(B, T.CP * Hl,
                                                                                                    dsa.KV_LORA)
    latv = lat.view(lat.shape[0] // dsa.KPOOL, dsa.KPOOL * dsa.KV_LORA)
    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    ins = {"q_idx": bf(q_idx.to(torch.bfloat16)), "wts": wts.numpy(), "pk_rows": bf(pk.view(-1, 4096)),
           "base_r": base_r.numpy(), "start": start.numpy(), "qa": bf(qa.contiguous()), "lat_rows": bf(latv)}
    art = tempfile.mkdtemp(prefix=f"site_{which}_B{B}_C{C}_")
    os.chdir(art)  # neuronx-cc writes its log into the working directory
    extra = ""
    if which.startswith("cc"):  # plan 40 step 2: cc<chunk>[w<world>]: the in-kernel TP all-gather, world 32 default
        ch, _, wd = which[2:].partition("w")
        fn, extra = "cp_site_cc_chunk_tkg", f", world={int(wd or 32)}, chunk={int(ch or 1)}"
    else:
        fn = "cp_site_tkg" if which == "pipe" else "cp_site_serial_tkg"
    src = (f"from merlin.serving.glm5_flash.neuron.ops.dsa_cp_site_nki import {fn} as F\n"
           f"def kern(q_idx, wts, pk_rows, base_r, start, qa, lat_rows):\n"
           f"    return F(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp={T.CP}, n={T.N}, Pl={Pl}{extra}, "
           f"debug=0)\n")
    open(os.path.join(art, "kwrap.py"), "w").write(src)
    sys.path.insert(0, art)
    import kwrap

    t0 = time.time()
    k = CompileKernel(func=kwrap.kern, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=birsim)
    opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
                   neuronx_cc_backend_opts=("--enable-perf-sim",))
    nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                                enable_cache=False)
    t1 = time.time()
    compiled = _compile_bir_to_neff(nir, opts, ins)
    t2 = time.time()
    res = dict(B=B, C=C, Pl=Pl, which=which, sched=SK.SCHED, trace_s=round(t1 - t0, 1), compile_s=round(t2 - t1, 1),
               neff_bytes=os.path.getsize(opts.output_path), art=art)
    if birsim:
        outs = compiled.birsim_outputs
        o_lat = torch.from_numpy(np.frombuffer(outs[0].tobytes(), dtype=np.uint16).copy()).view(torch.bfloat16)
        o_lat = o_lat.view(B, 64, 512)
        stats = torch.from_numpy(np.frombuffer(outs[1].tobytes(), dtype=np.float32).copy()).view(2, B * 64)
        sel = torch.from_numpy(np.frombuffer(outs[2].tobytes(), dtype=np.int32).copy()).view(B, 512)
        keep = torch.from_numpy(np.frombuffer(outs[3].tobytes(), dtype=np.float32).copy()).view(B, 512)
        os.environ["NKI_SIMULATOR"] = "1"
        dsa.set_cp_fuse(2, rows=((16, T.N), (24, T.N)))
        ref = T.mirror(q, q_idx, wts, W, lat, pk, base_r, start, C)
        res["birsim_vs_mirror"] = dict(sel=T.bits_equal(sel, ref[1]), keep=T.bits_equal(keep, ref[2]),
                                       o_lat=T.bits_equal(o_lat, ref[5]),
                                       stats=T.bits_equal(stats.view(2, B, 64), ref[6]))
    spans, engines = {}, {}
    for f in sorted(glob.glob(os.path.join(art, "perf_sim.nc0*_sg00.sg0000.Block1.json"))):
        ev = json.load(open(f))["engine_events"]
        a0 = min(e["start_ts"] for v in ev.values() for e in v)
        a1 = max(e["start_ts"] + e["duration_ns"] for v in ev.values() for e in v)
        core = os.path.basename(f).split(".")[1].split("_")[0]
        spans[core] = round((a1 - a0) / 1e3, 1)
        engines[core] = {n: dict(n=len(lst), busy_us=_union_us(lst)) for n, lst in ev.items()}
    res.update(perf_sim_span_us=spans, engines=engines)
    print("RESULT", json.dumps(res), flush=True)


def sweep():
    """python3 -m ...site_neff sweep B C 'sc:2,se:2,at:2,se_par:1,at_par:2;sc:...' : one perf-sim compile per schedule
    (the kernel traced with SCHED overridden), one RESULT line each."""
    B, C = int(sys.argv[2]), int(sys.argv[3])
    base = list(sys.argv)
    for sch in sys.argv[4].split(";"):
        wh, _, sch = sch.rpartition("@") if "@" in sch else ("pipe", "", sch)
        sys.argv = [base[0], str(B), str(C), wh or "pipe", "0", sch]
        for m in [m for m in list(sys.modules) if m == "kwrap"]:
            del sys.modules[m]
        try:
            main()
        except Exception as e:  # noqa: BLE001
            print("RESULT", json.dumps(dict(sched=sch, error=f"{type(e).__name__}: {str(e)[:300]}")), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "sweep":
        sweep()
    else:
        main()
