"""On-device self-test of the FLUX-3 megakernel against the PyTorch reference (CPU).

Run on a spare NeuronCore, never core 0 (reserved for vibesys jobs), e.g.
  NEURON_RT_VISIBLE_CORES=1 python selftest_flux3.py --mode-depth 1 --single-depth 1 --steps 1
Shrunk depths / steps keep the CPU reference fast; the defaults are the real case.
Exits non-zero when an output misses the grading band (error vs the FP32 oracle within
noise_factor x the BF16 reference's own error + rtol, and the peak rule).
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TRUSTED = os.environ.get("MEGABENCH_TRUSTED", os.path.join(HERE, "reference"))  # dir containing megabench/
sys.path.insert(1, TRUSTED)


def load_case(mode_depth: int | None = None, single_depth: int | None = None,
              steps: int | None = None) -> tuple[SimpleNamespace, dict]:
    """Load the FLUX 3 Action case spec from ``case.json`` with optional depth/step overrides."""
    with open(os.path.join(HERE, "case.json"), encoding="utf-8") as f:
        raw = json.load(f)
    p = dict(raw["params"])
    if mode_depth is not None:
        p["mode_depth"] = mode_depth
    if single_depth is not None:
        p["single_depth"] = single_depth
    if steps is not None:
        p["denoise_steps"] = steps
    raw["params"] = p
    return SimpleNamespace(**raw), raw


def _fp32_reference(ref, case, values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """FP32 oracle for the vendored task reference (when megabench.tasks.oracle is not installed)."""
    try:
        from megabench.tasks.oracle import fp32_reference
        return fp32_reference(ref, case, values)
    except ImportError:
        pass
    f32_values = {k: (v.float() if v.is_floating_point() else v) for k, v in values.items()}
    p = case.params
    guidance = {"video": float(p["video_guidance"]), "action": float(p["action_guidance"])}
    scale = float(p["action_scale"])
    fixed = {"video_cond": f32_values["video_cond"], "action_cond": f32_values["state"][None] * scale}

    def predict(samples: dict[str, torch.Tensor], tick: int) -> dict[str, torch.Tensor]:
        t = float(tick) / ref.TRAIN_TIMESTEPS
        content = {m: x.float() for m, x in samples.items()} | fixed
        null = ref.velocity(case, f32_values, f32_values["null_text"], content, t)
        cond = ref.velocity(case, f32_values, f32_values["text"], content, t)
        return {m: (null[m] + guidance[m] * (cond[m] - null[m])).float() for m in samples}

    out = ref.unipc({"video": f32_values["video_noise"], "action": f32_values["action_noise"]}, predict,
                    p["denoise_steps"], float(p["sampler_shift"]))
    return {"actions": out["action"] / scale, "video_latent": out["video"]}


def band(want, got, exact, case):
    exact = exact.double()
    err, ref_err = got.double() - exact, want.double() - exact
    scale = exact.norm().clamp_min(1e-300)
    d = {"rel": float(err.norm() / scale), "ref_rel": float(ref_err.norm() / scale),
         "max": float(err.abs().max()), "ref_max": float(ref_err.abs().max()),
         "to_ref_rel": float((got.double() - want.double()).norm() / scale)}
    d["pass"] = bool(d["rel"] <= case.noise_factor * d["ref_rel"] + case.rtol and
                     d["max"] <= case.noise_factor * d["ref_max"] + case.atol + case.rtol * float(exact.abs().max()))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode-depth", type=int)
    ap.add_argument("--single-depth", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--save", help="torch.save the outputs to this path")
    ap.add_argument("--against", help="compare the outputs bitwise with a --save file")
    args = ap.parse_args()
    from megabench.tasks import flux3_action as ref

    case, cd = load_case(args.mode_depth, args.single_depth, args.steps)
    t0 = time.time()
    values = ref.make_inputs(case, args.seed, "cpu")
    print(f"inputs {time.time() - t0:.1f}s", flush=True)
    import submission
    cd["execution"] = {"rank": 0, "world_size": 1, "device": "neuron:0", "backend": "neuron"}
    t0 = time.time()
    run = submission.build(cd)
    print(f"build {time.time() - t0:.1f}s", flush=True)
    dev = {k: v.contiguous().to("neuron:0") for k, v in values.items()}
    for i in range(args.runs):
        t0 = time.time()
        out = run(dev)
        torch.neuron.synchronize()
        print(f"run {i}: {time.time() - t0:.1f}s", flush=True)
    got = {k: v.cpu() for k, v in out.items()}
    for k, v in got.items():
        print(k, tuple(v.shape), v.dtype, "finite", bool(torch.isfinite(v).all()), "absmax", float(v.abs().max()))
    if args.save:
        torch.save(got, args.save)
    if args.against:
        other = torch.load(args.against, weights_only=True)
        for k in got:
            same = torch.equal(got[k], other[k])
            print(k, "bitwise equal" if same else "DIFFERS",
                  "maxdiff", float((got[k].double() - other[k].double()).abs().max()))
    if args.no_ref:
        return 0
    t0 = time.time()
    want = ref.reference(case, values)
    print(f"reference {time.time() - t0:.1f}s", flush=True)
    t0 = time.time()
    exact = _fp32_reference(ref, case, values)
    print(f"oracle {time.time() - t0:.1f}s", flush=True)
    ok = True
    for k in want:
        d = band(want[k], got[k], exact[k], case)
        print(k, json.dumps(d))
        ok &= d["pass"]
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
