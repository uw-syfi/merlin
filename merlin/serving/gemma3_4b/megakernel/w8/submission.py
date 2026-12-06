"""Gemma-3-4B W8A16 decode step, TP4 on one Trainium2 chip: one NKI kernel call per rank.

build(case) prepares constant tables (RoPE cos/sin for the fixed position, an index
table for the argmax, this rank's vocabulary offset), compiles the kernel with a warm-up
call on zero tensors of the real shapes, and returns run(inputs), which launches
gemma_kernel.gemma_step exactly once on the rank's input shards.
"""
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gemma_kernel import gemma_step  # noqa: E402

ARG_ORDER = ("ln1", "ln2", "ln3", "ln4", "qn", "kn", "fnorm",
             "wq", "wq_scale", "wk", "wk_scale", "wv", "wv_scale", "wo", "wo_scale",
             "wg", "wg_scale", "wu", "wu_scale", "wd", "wd_scale", "kcache", "vcache")


def _rope_table(context: int, head_dim: int) -> torch.Tensor:
    """cos/sin rows for local (theta 1e4) and global (theta 1e6, factor 8) layers, as
    common.rope computes them for position `context`, rounded to bf16 like the reference."""
    rows = []
    for theta, factor in ((10_000.0, 1.0), (1_000_000.0, 8.0)):
        inv = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
        phase = torch.outer(torch.tensor([float(context)], dtype=torch.float64) / factor, inv)
        phase = torch.cat((phase, phase), dim=-1)[0]
        rows.append(phase.cos().float().to(torch.bfloat16).float())
        rows.append(phase.sin().float().to(torch.bfloat16).float())
    return torch.stack(rows).contiguous()


def build(case: dict):
    p = case["params"]
    ex = case["execution"]
    rank, world, device = ex["rank"], ex["world_size"], ex["device"]
    vocab_local = p["vocab"] // world
    T = vocab_local // 128
    rope_tab = _rope_table(p["context"], p["head_dim"]).to(device)
    iota = (torch.arange(128, dtype=torch.float32)[:, None] * T
            + torch.arange(T, dtype=torch.float32)[None, :]).contiguous().to(device)
    rank_off = torch.tensor([[float(rank * vocab_local)]], dtype=torch.float32).to(device)

    def run(inputs: dict) -> dict:
        embed = inputs["embed"]
        shard = embed[rank * vocab_local:(rank + 1) * vocab_local]
        args = [inputs["token"].reshape(1, 1), embed, shard]
        args += [inputs[name] for name in ARG_ORDER]
        logits, tok, k_write, v_write = gemma_step(*args, rope_tab, iota, rank_off)
        return {"logits": logits, "next_token": tok.reshape(()),
                "k_write": k_write, "v_write": v_write}

    # Compile and load the kernel now (not inside the first timed call), on zero
    # tensors of the real shapes; all ranks build together, so the collectives meet.
    start = time.time()
    L, H, D = p["layers"], p["hidden"], p["head_dim"]
    qd, kd = p["q_heads"] * D // world, p["kv_heads"] * D // world
    inter = p["intermediate"] // world
    i8, bf, f32 = torch.int8, torch.bfloat16, torch.float32
    shapes = {
        "token": ((), torch.int64), "embed": ((p["vocab"], H), bf),
        "ln1": ((L, H), bf), "ln2": ((L, H), bf), "ln3": ((L, H), bf), "ln4": ((L, H), bf),
        "qn": ((L, D), bf), "kn": ((L, D), bf), "fnorm": ((H,), bf),
        "wq": ((L, qd, H), i8), "wq_scale": ((L, qd), f32),
        "wk": ((L, kd, H), i8), "wk_scale": ((L, kd), f32),
        "wv": ((L, kd, H), i8), "wv_scale": ((L, kd), f32),
        "wo": ((L, H, qd), i8), "wo_scale": ((L, H), f32),
        "wg": ((L, inter, H), i8), "wg_scale": ((L, inter), f32),
        "wu": ((L, inter, H), i8), "wu_scale": ((L, inter), f32),
        "wd": ((L, H, inter), i8), "wd_scale": ((L, H), f32),
        "kcache": ((L, p["context"], p["kv_heads"] // world, D), bf),
        "vcache": ((L, p["context"], p["kv_heads"] // world, D), bf),
    }
    if os.environ.get("GEMMA_SKIP_WARMUP") != "1":
        dummy = {name: torch.zeros(shape, dtype=dt).to(device) for name, (shape, dt) in shapes.items()}
        out = run(dummy)
        torch.neuron.synchronize()
        for name, value in out.items():
            want = (torch.int64 if name == "next_token" else torch.float32 if name == "logits"
                    else torch.bfloat16)
            if value.dtype != want:
                print(f"[gemma rank {rank}] warm-up output {name} has dtype {value.dtype}, want {want}",
                      flush=True)
        del dummy, out
        print(f"[gemma rank {rank}] kernel compiled and warmed up in {time.time() - start:.1f}s",
              flush=True)
    return run
