"""FLUX 3 Action DROID serving engine on one logical Trainium2 NeuronCore.

Request path (BFL ``FluxActionPolicy.predict_from_composite`` for the released DROID base policy):

1. host: the 540x640 uint8 composite -> [0, 1] -> reflect-padded 544x736 canvas in [-1, 1] (BF16);
   the state's gripper flipped (1 - g), no normalization (``state_normalization`` is null);
2. text: Qwen3-VL contexts of the caption and of the empty CFG-null caption, cached per caption;
3. VAE: the canvas' normalized latent (``vae.Encoder``, single frame), 17x20 tokens of 96 channels,
   compiled for the NeuronCore with ``torch.compile(backend="neuron")``;
4. DiT: 4 Cosmos-UniPC steps x 2 CFG passes in ONE NKI megakernel call (the MegaBench submission),
   weights resident on the core, noise drawn on the host from the request seed exactly as BFL does;
   with ``tp`` > 1 the call runs tensor-parallel on cores 0..tp-1 (``tp.DiTGroup``: rank 0 here,
   ranks 1..tp-1 in worker processes; heads / MLP features split, one all-reduce per block);
5. host: actions / action_scale are the targets (absolute, unnormalized), gripper flipped back.

Every stage is timed; the device is synchronized at stage boundaries so the split is exact.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

COMPOSITE_HW = (540, 640)
CANVAS_HW = (544, 736)
LATENT_HW = (17, 20)
LATENT_CHANNELS = 96
PRED_FRAMES = 8
CHUNK, ACTION_DIM = 32, 8

CASE = "wam-chunk-step-flux3-action-7b-droid-trn2-nc1"
MEGAKERNEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "megakernel")


def _sync():
    sync = getattr(getattr(torch, "neuron", None), "synchronize", None)
    if sync is not None:
        sync()


def pad_composite(composite: np.ndarray) -> torch.Tensor:
    """uint8 ``(540, 640, 3)`` -> canvas ``(3, 544, 736)`` BF16 in [-1, 1] (``packing.pad_composite``)."""
    x = torch.from_numpy(np.ascontiguousarray(composite)).permute(2, 0, 1).float().div_(255.0)
    ch, cw = CANVAS_HW
    x = F.pad(x[None], (0, cw - x.shape[-1], 0, ch - x.shape[-2]), mode="reflect")[0]
    return x.mul_(2.0).sub_(1.0).to(torch.bfloat16)


def request_noise(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``policy._sample``'s noise for ``seed``, in the engine's token layouts."""
    rng = torch.Generator().manual_seed(seed)
    video = torch.randn(1, LATENT_CHANNELS, PRED_FRAMES, *LATENT_HW, generator=rng)
    action = torch.randn(1, ACTION_DIM, CHUNK, generator=rng)
    return video[0].reshape(LATENT_CHANNELS, -1).T.contiguous(), action[0].T.contiguous()


@dataclass
class Timing:
    stages_ms: dict[str, float] = field(default_factory=dict)
    text_cache_hit: bool = True

    def total(self) -> float:
        return sum(self.stages_ms.values())


class Engine:
    def __init__(self, *, dit_path: str, vae_path: str, text_dir: str, submission_dir: str = MEGAKERNEL_DIR,
                 device: str = "neuron:0", text_threads: int | None = None, tp: int = 1, log=print):
        import json
        from types import SimpleNamespace

        sys.path.insert(0, submission_dir)
        from . import text as text_mod
        from . import vae as vae_mod
        from .weights import load_dit

        self.device, self.log = device, log
        with open(os.path.join(submission_dir, "case.json")) as f:
            self.case = SimpleNamespace(**json.load(f))
        assert self.case.id == CASE, self.case.id
        self.tp, self.group = tp, None
        if tp > 1:  # before anything else touches the device: the workers join the process group
            from .tp import DiTGroup

            assert device == "neuron:0", "tensor-parallel DiT: rank 0 is neuron:0"
            self.group = DiTGroup(dit_path, tp, submission_dir, self.case.params, log=log)
            self.weights = self.group.weights
        else:
            t0 = time.perf_counter()
            weights = load_dit(dit_path)
            self.weights = {k: v.to(device) for k, v in weights.items()}
            del weights
            log(f"engine: DiT weights on {device} in {time.perf_counter() - t0:.0f} s "
                f"({sum(v.numel() * v.element_size() for v in self.weights.values()) / 1e9:.2f} GB)")
        t0 = time.perf_counter()
        self.vae = torch.compile(vae_mod.load_encoder(vae_path).to(device), backend="neuron", fullgraph=True)
        log(f"engine: VAE encoder loaded in {time.perf_counter() - t0:.0f} s")
        t0 = time.perf_counter()
        self.text = text_mod.TextContexts(text_dir, device=device, threads=text_threads)
        log(f"engine: text encoder loaded in {time.perf_counter() - t0:.0f} s")
        self._kernels: dict[tuple[int, int], object] = {}
        self.submission_dir = submission_dir

    # ---------------------------------------------------------------- DiT kernels per text bucket
    def _kernel(self, text_tokens: int, null_tokens: int):
        key = (text_tokens, null_tokens)
        if self.group is not None:
            return self.group.kernel(text_tokens, null_tokens)
        if key not in self._kernels:
            import importlib.util

            import flux3_step  # the submission's module; its stack depths are read when the kernel is traced

            # Serving keeps the VAE encoder (1.3 GB + buffers) on the same 24 GB core as the DiT, so fewer
            # joint layers keep a persistent transposed copy than in the DiT-only benchmark (the rest are
            # transposed per denoise step).
            flux3_step.JSTACK = int(os.environ.get("FLUX3_JSTACK", "20"))
            self.log(f"engine: joint transposed stack depth {flux3_step.JSTACK}")
            spec = importlib.util.spec_from_file_location(
                f"flux3_submission_{text_tokens}_{null_tokens}", os.path.join(self.submission_dir, "submission.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            params = self.case.params | {"text_tokens": text_tokens, "null_text_tokens": null_tokens}
            self._kernels[key] = mod.build({"params": params, "execution": {"device": self.device}})
            self.log(f"engine: built the DiT kernel for text buckets {key}")
        return self._kernels[key]

    # ---------------------------------------------------------------- one request
    @torch.no_grad()
    def infer(self, composite: np.ndarray, state: np.ndarray, prompt: str, seed: int,
              sync_stages: bool = True) -> tuple[np.ndarray, Timing]:
        tm = Timing()
        mark = time.perf_counter()

        def stage(name: str):
            nonlocal mark
            if sync_stages:
                _sync()
            now = time.perf_counter()
            tm.stages_ms[name] = (now - mark) * 1e3
            mark = now

        assert composite.shape == (*COMPOSITE_HW, 3) and composite.dtype == np.uint8, composite.shape
        canvas = pad_composite(composite).to(self.device)
        flipped = torch.as_tensor(state, dtype=torch.float32).clone()
        flipped[-1] = 1.0 - flipped[-1]
        video_noise, action_noise = request_noise(seed)
        dev_inputs = {"state": flipped.to(self.device), "video_noise": video_noise.to(self.device),
                      "action_noise": action_noise.to(self.device)}
        stage("host_pre")

        ctx, hit = self.text.get(prompt)
        null, _ = self.text.get("")
        tm.text_cache_hit = hit
        stage("text")

        video_cond = self.vae(canvas)
        stage("vae_encode")

        kernel = self._kernel(ctx.shape[0], null.shape[0])
        out = kernel(self.weights | dev_inputs | {"text": ctx, "null_text": null, "video_cond": video_cond})
        stage("dit")

        targets = out["actions"].float().cpu()
        actions = targets.clone()
        actions[:, -1] = 1.0 - actions[:, -1]
        stage("host_post")
        return actions.numpy().astype(np.float32), tm

    def warmup(self, prompt: str = "warm-up request", n: int = 2) -> list[Timing]:
        image = np.zeros((*COMPOSITE_HW, 3), dtype=np.uint8)
        state = np.zeros(ACTION_DIM, dtype=np.float32)
        return [self.infer(image, state, prompt, seed=0)[1] for _ in range(n)]

    def close(self):
        if self.group is not None:
            self.group.close()
