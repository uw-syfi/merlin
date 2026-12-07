"""Released FLUX 3 Action DiT checkpoint -> the NKI engine's weight layout.

The engine (``../megakernel``, MegaBench ``submissions/flux3_action_trn2_nc1``) takes the MegaBench task's tensors:
per-stream stacks ``[stream, depth, ...]`` in stream order (txt, video, video_cond, action,
action_cond) and joint stacks ``[layer, ...]``. The name mapping is the inverse of the one the
MegaBench task was validated with against BFL's ``JointSingleSeq`` (scratchpad eqv/check_bfl.py).
``vector_in`` is unused (its input, the pooled vector, is zero and it has no bias), and the
conditioning streams' final layers are discarded upstream.
"""

from __future__ import annotations

import torch

STREAMS = ("txt", "video", "video_cond", "action", "action_cond")
BLOCK = (("wq", "q_proj"), ("wk", "k_proj"), ("wv", "v_proj"), ("wo", "attn_out"),
         ("mlp_in", "mlp_in"), ("mlp_out", "mlp_out"))


def load_dit(path: str, modality: str = "action_prediction_droid", mode_depth: int = 5,
             single_depth: int = 28) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    names = {"txt": "txt", "video": "video", "video_cond": "video_cond",
             "action": modality, "action_cond": f"{modality}_cond"}
    with safe_open(path, "pt") as f:
        used = set()

        def get(key: str) -> torch.Tensor:
            used.add("dit." + key)
            t = f.get_tensor("dit." + key)
            assert t.dtype == torch.bfloat16, (key, t.dtype)
            return t

        v: dict[str, torch.Tensor] = {}
        for m in ("video", "video_cond", "action", "action_cond"):
            v[f"emb_{m}"] = get(f"emb_in.{names[m]}.weight")
        v["txt_in"] = get("txt_in.weight")
        v["time_in1"] = get("time_in.in_layer.weight")
        v["time_in2"] = get("time_in.out_layer.weight")
        v["early_mod"] = torch.stack([get(f"early_stream_modulations.{names[m]}.lin.weight") for m in STREAMS])
        v["single_mod"] = torch.stack([get(f"single_stream_modulations.{names[m]}.lin.weight") for m in STREAMS])

        def mode_prefix(m: str, d: int) -> str:
            return f"txt_mode_blocks.{d}" if m == "txt" else f"content_mode_blocks.{names[m]}.{d}"

        for ours, theirs in BLOCK:
            v[f"mode_{ours}"] = torch.stack([torch.stack([get(f"{mode_prefix(m, d)}.{theirs}.weight")
                                                          for d in range(mode_depth)]) for m in STREAMS])
            v[f"single_{ours}"] = torch.stack([get(f"single_blocks.{l}.{theirs}.weight")
                                               for l in range(single_depth)])
        for ours, theirs in (("q_norm", "query_norm"), ("k_norm", "key_norm")):
            v[f"mode_{ours}"] = torch.stack([torch.stack([get(f"{mode_prefix(m, d)}.norm.{theirs}.scale")
                                                          for d in range(mode_depth)]) for m in STREAMS])
            v[f"single_{ours}"] = torch.stack([get(f"single_blocks.{l}.norm.{theirs}.scale")
                                               for l in range(single_depth)])
        for m in ("video", "action"):
            v[f"final_mod_{m}"] = get(f"final_layer.{names[m]}.adaLN_modulation.1.weight")
            v[f"final_{m}"] = get(f"final_layer.{names[m]}.linear.weight")
        unused = sorted(set(f.keys()) - used)
    allowed = ("dit.vector_in.", f"dit.final_layer.{names['video_cond']}.", f"dit.final_layer.{names['action_cond']}.")
    assert all(k.startswith(allowed) for k in unused), unused
    return {k: t.contiguous() for k, t in v.items()}
