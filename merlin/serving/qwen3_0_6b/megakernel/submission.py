"""Qwen3-0.6B decode step, TP=4 on one trn2 chip: one NKI kernel call per step and rank.

build() prepares small model constants on the rank's core (identity matrix, RoPE row for
the decode position, the rank's global vocabulary indices); run() makes exactly one
kernel call. All math, including the cross-rank all-reduces and the global argmax,
happens inside the kernel (qwen3_step_kernel.py).
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qwen3_step_kernel import BIG, P, qwen3_step  # noqa: E402

THETA = 1.0e6
# Safeguard 2: the first call compiles and loads the kernel; if that first kernel() call has
# not returned within this many seconds, print where it stalled and exit. The timer is
# cancelled as soon as the first call returns (or raises); later calls have no timer.
STALL_S = float(os.environ.get("QWEN3_NKI_STALL_S", "1500"))


def _constants(case, rank, world, device):
    import torch

    p = case["params"]
    d, vocab, ctx = p["head_dim"], p["vocab"], p["context"]
    inv = THETA ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    ang = float(ctx) * inv
    ang = torch.cat([ang, ang])
    rope = torch.stack([ang.cos().float(), ang.sin().float()]).to(torch.bfloat16)  # [2, D]
    eye = torch.eye(P, dtype=torch.bfloat16)
    vr = vocab // world
    # Partition-major vocab layout of the kernel tail: lg[p, j] = local row p*nv + j for
    # j < nv; column nv holds the remainder rows nv*P + p (p < vr - nv*P; others masked).
    nv = vr // P
    q = torch.arange(P, dtype=torch.float64)[:, None]
    j = torch.arange(nv, dtype=torch.float64)[None, :]
    loc = torch.cat([q * nv + j, nv * P + q], dim=1)  # [P, nv + 1]
    gidx = (loc + rank * vr - BIG).float()  # global index - BIG
    # argmax slots: cols nv+1+8c .. +8 of row 0 one-hot the slot 2*rank + c of core c
    oh = torch.zeros(P, 16, dtype=torch.float32)
    for c in range(2):
        oh[:, c * 8 + 2 * rank + c] = 1.0
    gidx = torch.cat([gidx, oh], dim=1)  # [P, nv + 1 + 16]
    return (eye.to(device).contiguous(), rope.to(device).contiguous(),
            gidx.to(device).contiguous())


def build(case: dict):
    import torch
    from nki.collectives import ReplicaGroup

    ex = case.get("execution") or {}
    rank = int(ex.get("tp_rank", ex.get("rank", 0)))
    world = int(ex.get("world_size", 1))
    device = ex.get("device", f"neuron:{rank}")
    vocab = case["params"]["vocab"]
    vr = vocab // world
    eye, rope, gidx = _constants(case, rank, world, device)
    torch.neuron.synchronize()
    rg = ReplicaGroup([list(range(world))])
    kernel = qwen3_step[2]  # LNC=2 launch grid
    os.chdir(tempfile.mkdtemp(prefix="qwen3_nki_"))  # neuronx-cc writes logs to cwd

    import threading

    state = {"first": True}

    def _stalled():
        print(f"qwen3_step[rank {rank}]: first kernel call (compile + load + collectives) made "
              f"no progress within {STALL_S:.0f}s; exiting", file=sys.stderr, flush=True)
        os._exit(3)

    def run(inputs: dict) -> dict:
        lm_head = inputs["embed"][rank * vr:(rank + 1) * vr]
        args = (inputs["token"].reshape(1), inputs["ln1"], inputs["wq"], inputs["wk"],
                inputs["wv"], inputs["qn"], inputs["kn"], inputs["wo"], inputs["ln2"],
                inputs["wg"], inputs["wu"], inputs["wd"], inputs["fnorm"], inputs["embed"],
                lm_head, inputs["kcache"], inputs["vcache"], eye, rope, gidx, rg)
        if state["first"]:
            state["first"] = False
            timer = threading.Timer(STALL_S, _stalled)
            timer.daemon = True
            timer.start()
            try:
                logits, next_token, k_write, v_write = kernel(*args)
            finally:
                timer.cancel()
        else:
            logits, next_token, k_write, v_write = kernel(*args)
        return {"logits": logits, "next_token": next_token.reshape(()),
                "k_write": k_write, "v_write": v_write}

    return run
