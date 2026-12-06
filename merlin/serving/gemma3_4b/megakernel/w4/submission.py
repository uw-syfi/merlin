"""Gemma-3-4B W4A16 decode step: one NKI kernel call per tensor-parallel rank.

``build(case)`` prepares the host-side constants (rotary table for the fixed decode position,
the int64 next-token buffer and its int32 alias), runs a device self-test of the kernel at the
real geometry (on by default; ``GEMMA_W4_SELFTEST=0`` skips it), and returns ``run``.
``run`` issues exactly one NKI kernel call and only view ops on its results.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ARG_ORDER = ("token", "embed", "ln1", "ln2", "ln3", "ln4", "qn", "kn", "fnorm",
             "wq", "wq_scale", "wk", "wk_scale", "wv", "wv_scale", "wo", "wo_scale",
             "wg", "wg_scale", "wu", "wu_scale", "wd", "wd_scale", "kcache", "vcache")


class _Watchdog:
    """Exit the process when a phase (compile + first run) makes no progress in time."""

    def __init__(self, what: str, seconds: float):
        self.what, self.done = what, threading.Event()
        self.start = time.time()
        threading.Thread(target=self._watch, args=(seconds,), daemon=True).start()

    def _watch(self, seconds):
        if not self.done.wait(seconds):
            print(f"[gemma_w4] STALL: {self.what} made no progress in {seconds:.0f} s; exiting",
                  file=sys.stderr, flush=True)
            os._exit(3)

    def stop(self):
        self.done.set()
        return time.time() - self.start


def build(case: dict):
    import torch

    from gemma_w4_kernel import gemma_w4_step
    from rope_tables import rope_table

    p = case["params"]
    ex = case.get("execution") or {}
    rank, world = int(ex.get("tp_rank", ex.get("rank", 0))), int(ex.get("world_size", 1))
    device = ex.get("device", "neuron:0")
    layers, context = p["layers"], p["context"]
    assert p["batch"] == 1 and p.get("tokens", 1) == 1 and p["bits"] == 4

    # The compiler writes its logs into the working directory: give it a fresh one.
    os.chdir(tempfile.mkdtemp(prefix="gemma_w4_"))

    rope = rope_table(p["head_dim"], context).to(device)
    # next_token is int64; NKI has no 64-bit type, so the kernel writes [low, high] int32
    # words through an int32 alias of a persistent int64 buffer, rewritten on every call.
    tok64 = torch.zeros((1,), dtype=torch.int64, device=device)
    tok32 = tok64.view(torch.int32)

    def run(inputs: dict) -> dict:
        logits, k_write, v_write = gemma_w4_step(
            *(inputs[name] for name in ARG_ORDER), rope, tok32,
            n_layers=layers, world=world, rank=rank)
        return {"logits": logits.view(-1), "next_token": tok64.view(()),
                "k_write": k_write, "v_write": v_write}

    if os.environ.get("GEMMA_W4_SELFTEST", "1") != "0":
        from selftest import self_test

        dog = _Watchdog("self-test (kernel compile + first run)",
                        float(os.environ.get("GEMMA_W4_STALL_S", "1500")))
        self_test(run, p, rank, world, device)
        print(f"[gemma_w4] rank {rank}: self-test passed in {dog.stop():.1f} s", flush=True)
    return run
