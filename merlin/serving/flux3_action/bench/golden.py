"""BFL reference outputs for real DROID observations (CPU, sandboxed; NATTEN replaced by a brute-force stand-in).

Runs ``FluxActionPolicy.predict_from_composite`` of BFL's flux-action code on the released DROID base
policy with the serving setting ``single_frame_encode = True`` (what ``prepare_inference`` sets), once with
the DiT in BF16 (as released) and once in FP32 (the yardstick), and saves the actions plus the text
context and the VAE conditioning latent so the Trainium engine can be compared stage by stage.

usage: python -I golden.py BFL_SRC NATTEN_STUB TRACES OUT
"""
import json
import sys
import time

bfl, stub, traces, out = sys.argv[1:5]
sys.path[:0] = [bfl, stub]

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(int(__import__("os").environ.get("THREADS", "8")))
from flux_action.models.text_encoder import load_text_encoder  # noqa: E402
from flux_action.models.video_vae import load_video_vae  # noqa: E402
from flux_action.policy import FluxActionPolicy  # noqa: E402
from flux_action.processing import packing  # noqa: E402

FIXTURES = [(0, 100, 1), (5, 250, 2), (12, 50, 3)]  # (episode file index, frame, seed)

weights_dir = __import__("os").environ.get("FLUX3_WEIGHTS", "/weights")
t0 = time.perf_counter()
policy = FluxActionPolicy.from_pretrained(
    f"{weights_dir}/flux-3-action-droid", device="cpu",
    video_vae=load_video_vae(f"{weights_dir}/flux-3-action-base/video_vae.safetensors", "cpu"),
    text_encoder=load_text_encoder(f"{weights_dir}/flux-3-action-base/text_encoder", "cpu"))
policy.config.single_frame_encode = True
print(f"loaded in {time.perf_counter() - t0:.0f} s", flush=True)

import glob  # noqa: E402

paths = sorted(glob.glob(f"{traces}/ep_*.npz"))
results = []
for dtype in (torch.bfloat16, torch.float32):
    policy.dit.to(dtype)
    policy.set_compute_dtype(None)
    policy.reset()
    for k, (ei, f, seed) in enumerate(FIXTURES):
        d = np.load(paths[ei])
        meta = json.load(open(paths[ei][:-4] + ".json"))
        comp, state, prompt = d["composite"][f], d["state"][f], meta["caption"]
        t = time.perf_counter()
        with torch.no_grad():
            actions = policy.predict_from_composite(torch.from_numpy(comp.copy()), torch.from_numpy(state.copy()),
                                                    prompt, seed=seed).float().numpy()
        el = time.perf_counter() - t
        rec = {"episode_file": paths[ei].split("/")[-1], "frame": f, "seed": seed, "prompt": prompt,
               "dtype": str(dtype), "seconds": el}
        save = {"actions": actions, "composite": comp, "state": state}
        if dtype == torch.bfloat16:  # stage outputs (the DiT dtype does not change them)
            with torch.no_grad():
                ctx, _ = policy._context(prompt, torch.device("cpu"))
                null, _ = policy._context("", torch.device("cpu"))
                canvas = packing.pad_composite(torch.from_numpy(comp.copy()).permute(2, 0, 1)[None].float() / 255,
                                               policy.config.canvas_hw)
                flipped = policy._flip(torch.from_numpy(state.copy()).float()[None])
                cond = policy._encode_canvas(canvas, flipped)
            save |= {"ctx": ctx[0].float().numpy(), "null_ctx": null[0].float().numpy(),
                     "video_cond": cond["x_video_cond"][0].float().numpy()}
        np.savez(f"{out}/golden_{k}_{str(dtype).split('.')[-1]}.npz", **save)
        results.append(rec)
        print(json.dumps(rec), "a0", np.round(actions[0], 4).tolist(), flush=True)
json.dump(results, open(f"{out}/golden.json", "w"), indent=1)
print("done")
