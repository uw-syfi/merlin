"""Trainium engine vs BFL's reference pipeline on real DROID observations, stage by stage.

Reads ``golden_{k}_{bfloat16,float32}.npz`` (tools/golden.py) and reports relative L2 errors of the text
context, the VAE conditioning latent and the actions, against BFL BF16 (as released) and BFL with an FP32
DiT (the yardstick). The DiT is also run on BFL's own context and latent to isolate its error.
Actions are compared on the 7 joints (radians) and the gripper separately.

usage: python -I parity.py   (inside run.sh: /results/parity holds the golden files)
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from merlin.serving.flux3_action.engine import engine as E  # noqa: E402
from merlin.serving.flux3_action.engine.server import resolve_weight_paths  # noqa: E402

D = os.path.join(os.environ.get("FLUX3_RESULTS", "/results"), "parity")
gold = json.load(open(f"{D}/golden.json"))
dit_path, vae_path, text_dir = resolve_weight_paths()
eng = E.Engine(dit_path=dit_path, vae_path=vae_path, text_dir=text_dir, text_threads=8,
               tp=int(os.environ.get("FLUX3_TP", "1")))


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def act_err(a, b):
    return {"rel": rel(a, b), "joints_max_abs_rad": float(np.abs(a[:, :7] - b[:, :7]).max()),
            "joints_mean_abs_rad": float(np.abs(a[:, :7] - b[:, :7]).mean()),
            "gripper_max_abs": float(np.abs(a[:, 7] - b[:, 7]).max())}


rows = []
n = len(gold) // 2
for k in range(n):
    g16 = np.load(f"{D}/golden_{k}_bfloat16.npz")
    g32 = np.load(f"{D}/golden_{k}_float32.npz")
    meta = gold[k]
    comp, state, prompt, seed = g16["composite"], g16["state"], meta["prompt"], meta["seed"]
    with torch.no_grad():
        ctx, _ = eng.text.get(prompt)
        null, _ = eng.text.get("")
        vc = eng.vae(E.pad_composite(comp).to(eng.device))
        actions, tm = eng.infer(comp, state, prompt, seed)
        # DiT alone on BFL's own context and latent
        flipped = torch.as_tensor(state, dtype=torch.float32).clone()
        flipped[-1] = 1 - flipped[-1]
        vn, an = E.request_noise(seed)
        kern = eng._kernel(g16["ctx"].shape[0], g16["null_ctx"].shape[0])
        to = lambda x, dt: torch.as_tensor(x).to(dt).to(eng.device)  # noqa: E731
        out = kern(eng.weights | {"text": to(g16["ctx"], torch.bfloat16), "null_text": to(g16["null_ctx"], torch.bfloat16),
                                  "video_cond": to(g16["video_cond"], torch.bfloat16), "state": flipped.to(eng.device),
                                  "video_noise": vn.to(eng.device), "action_noise": an.to(eng.device)})
        dit_only = out["actions"].float().cpu().numpy()
        dit_only[:, -1] = 1 - dit_only[:, -1]
    r = {"fixture": k, "episode_file": meta["episode_file"], "frame": meta["frame"], "prompt": prompt,
         "text_ctx_rel_vs_bfl": rel(ctx.float().cpu().numpy(), g16["ctx"]),
         "null_ctx_rel_vs_bfl": rel(null.float().cpu().numpy(), g16["null_ctx"]),
         "video_cond_rel_vs_bfl": rel(vc.float().cpu().numpy(), g16["video_cond"]),
         "actions_ours_vs_bfl_fp32": act_err(actions, g32["actions"]),
         "actions_bfl_bf16_vs_bfl_fp32": act_err(g16["actions"], g32["actions"]),
         "actions_ours_vs_bfl_bf16": act_err(actions, g16["actions"]),
         "dit_only_ours_vs_bfl_fp32": act_err(dit_only, g32["actions"]),
         "stages_ms": tm.stages_ms}
    rows.append(r)
    print(json.dumps(r), flush=True)
json.dump(rows, open(f"{D}/parity.json", "w"), indent=1)
eng.close()
