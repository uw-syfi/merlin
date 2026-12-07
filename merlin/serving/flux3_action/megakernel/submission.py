"""FLUX-3 action chunk step as one NKI megakernel call (see flux3_kernel.py)."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def _reference_module():
    try:
        from megabench.tasks import flux3_action as ref  # the evaluator's trusted copy
    except ImportError:
        sys.path.insert(0, os.path.join(_HERE, "reference"))
        from megabench.tasks import flux3_action as ref
    return ref


# Stall bound on the first call (NKI trace + neuronx-cc compile + load + dispatch). Locally the
# whole first call takes ~20 s; a stall far beyond that is reported and the process exits
# instead of waiting out the check's own timeout.
FIRST_CALL_STALL_S = float(os.environ.get("FLUX3_FIRST_CALL_STALL_S", "900"))


def build(case: dict):
    import threading

    import torch

    # The cross-process NKI trace cache keys on the kernel function and argument shapes, not on
    # the closure geometry; compiling costs ~10 s, so always trace fresh.
    os.environ["NKI_ENABLE_TRACE_CACHE"] = "0"

    import flux3_consts as fc
    import flux3_step as fk

    ref = _reference_module()
    params = case["params"]
    ex = case.get("execution") or {}
    tp = int(ex.get("world_size", 1))
    rank = int(ex.get("tp_rank", ex.get("rank", 0)))
    device = ex.get("device", f"neuron:{rank}")
    g = fc.geometry(params)
    consts = fc.build_constants(params, ref, SimpleNamespace(params=params))
    dev_consts = {k: v.contiguous().to(device) for k, v in consts.items() if k in fk.CONST_NAMES}
    kernel = fk.jit_step_kernel(g, tp)
    names = fk.ARG_NAMES
    # tp > 1: this rank's slices of the block weights (fk.shard_weights), cut once per weight
    # tensor (keyed by its storage) and kept on the device; activations / small weights whole
    sharded = {}

    def rank_inputs(inputs: dict) -> dict:
        if tp == 1 or ex.get("weights_sharded"):  # the caller passes this rank's slices
            return inputs
        out = dict(inputs)
        for k in fk.SHARDED_NAMES:
            v = inputs[k]
            key = (k, v.data_ptr(), tuple(v.shape))
            if key not in sharded:
                sharded[key] = fk.shard_weight(k, v.cpu(), rank, tp).to(device)
            out[k] = sharded[key]
        return out

    first = [True]

    def _stalled():
        print(f"flux3 submission: first kernel call (trace/compile/load) made no progress for "
              f"{FIRST_CALL_STALL_S:.0f} s; exiting", file=sys.stderr, flush=True)
        os._exit(3)

    def run(inputs: dict) -> dict:
        inputs = rank_inputs(inputs)
        args = [inputs[k] if k in inputs else dev_consts[k] for k in names]
        if first[0]:
            timer = threading.Timer(FIRST_CALL_STALL_S, _stalled)
            timer.daemon = True
            timer.start()
            try:
                actions, video_latent = kernel(*args)
            finally:
                timer.cancel()
            first[0] = False
        else:
            actions, video_latent = kernel(*args)
        return {"actions": actions, "video_latent": video_latent}

    return run

