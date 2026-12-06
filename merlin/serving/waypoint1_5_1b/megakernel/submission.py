"""Waypoint-1.5-1B latent_frame step as ONE NKI kernel call (see wp_kernel.py)."""
import os
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import wp_kernel as K  # noqa: E402

# First call (compile + load + run) must finish within this many seconds.
FIRST_CALL_STALL_S = float(os.environ.get("WP_FIRST_CALL_STALL_S", "2700"))


def build(case: dict):
    import torch

    p = case["params"]
    assert (p["layers"], p["hidden"], p["q_heads"], p["kv_heads"], p["head_dim"], p["frame_index"],
            p["tokens_per_frame"]) == (24, 2048, 32, 16, 64, 128, 512), "kernel is specialized to this case"
    device = case.get("execution", {}).get("device", "neuron:0")
    consts = K.host_constants(p["layers"], p["frame_index"])
    cargs = []
    for name in K.CONST_ORDER:
        t = torch.from_numpy(consts[name])
        if name == "mats":
            t = t.to(torch.bfloat16)
        cargs.append(t.contiguous().to(device))
    kernel = K.build_kernel(p["layers"])
    state = {"first": True}

    def run(inputs: dict) -> dict:
        args = [inputs[n] for n in K.WEIGHT_ORDER] + cargs
        if not state["first"]:
            latent, k_write, v_write = kernel(*args)
            return {"latent": latent, "k_write": k_write, "v_write": v_write}
        # First call compiles: run neuronx-cc from a fresh temp dir, under a stall watchdog.
        done = threading.Event()
        start = time.time()

        def watchdog():
            if not done.wait(FIRST_CALL_STALL_S):
                print(f"[submission] first kernel call (compile/load/run) stalled for "
                      f"{time.time() - start:.0f}s; aborting", flush=True)
                os._exit(3)

        threading.Thread(target=watchdog, daemon=True).start()
        cwd = os.getcwd()
        os.chdir(tempfile.mkdtemp(prefix="wp_ncc_"))
        try:
            latent, k_write, v_write = kernel(*args)
        finally:
            os.chdir(cwd)
            done.set()
        print(f"[submission] first call {time.time() - start:.1f}s", flush=True)
        state["first"] = False
        return {"latent": latent, "k_write": k_write, "v_write": v_write}

    return run
