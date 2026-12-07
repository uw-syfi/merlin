"""Conversation prompt builder: ChatML system card + optional voice reference clip."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .codec import VibeVoiceCodec
from .config import HaruConfig


def system_prompt_ids(tokenizer, system_prompt: str) -> list[int]:
    if not system_prompt or tokenizer is None:
        return []
    text = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
    return tokenizer.encode(text, add_special_tokens=False).ids


def reference_ids(frames: int, pad_id: int, eop_id: int) -> list[int]:
    return [pad_id] * (frames - 1) + [eop_id] if frames > 0 else []


def reference_frames(num_samples: int, frame_samples: int) -> int:
    return math.ceil(num_samples / frame_samples)


@dataclass
class Prompt:
    tokens: torch.Tensor  # [n]
    model_latents: torch.Tensor  # [n, D]
    user_latents: torch.Tensor  # [n, D]
    model_mask: torch.Tensor  # [n] bool
    user_mask: torch.Tensor  # [n] bool

    @property
    def length(self) -> int:
        return int(self.tokens.shape[0])


def silence_latent(codec: VibeVoiceCodec) -> torch.Tensor:
    cached = getattr(codec, "_silence_latent", None)
    if cached is None:
        silence = torch.zeros(16 * codec.config.frame_samples)
        cached = codec.encode(silence)[0, -1].float()
        codec._silence_latent = cached
    return cached


def _room_tone(
    codec: VibeVoiceCodec, reference: torch.Tensor | None, ref_latents: torch.Tensor | None
) -> torch.Tensor:
    frame = codec.config.frame_samples
    whole = 0 if reference is None else len(reference) // frame
    if ref_latents is None or whole == 0:
        return silence_latent(codec)
    energy = reference[: whole * frame].reshape(whole, -1).square().mean(dim=1)
    return ref_latents[int(energy.argmin())]


@torch.no_grad()
def build_prompt(
    config: HaruConfig,
    codec: VibeVoiceCodec,
    tokenizer,
    system_prompt: str = "",
    reference: torch.Tensor | None = None,
    speak_first: bool = False,
    generator: torch.Generator | None = None,
) -> Prompt:
    device = codec.device
    pad, eop = config.pad_token_id, config.eop_token_id
    card = system_prompt_ids(tokenizer, system_prompt)
    ref_latents = None
    if reference is not None and len(reference):
        ref_latents = codec.sample(codec.encode(reference), generator)[0].float()
    n_ref = 0 if ref_latents is None else int(ref_latents.shape[0])
    grid = [pad, eop] if speak_first else []
    if not card and not n_ref and not grid:
        grid = [pad]
    tokens = card + reference_ids(n_ref, pad, eop) + grid
    n, n_card, n_grid = len(tokens), len(card), len(grid)

    model_latents = torch.zeros(n, config.latent_dim, device=device)
    user_latents = torch.zeros(n, config.latent_dim, device=device)
    if n_ref:
        model_latents[n_card : n_card + n_ref] = ref_latents
    if n_grid:
        model_latents[n - n_grid :] = _room_tone(codec, reference, ref_latents)
        user_latents[n - n_grid :] = silence_latent(codec)
    positions = torch.arange(n, device=device)
    return Prompt(
        tokens=torch.tensor(tokens, device=device, dtype=torch.long),
        model_latents=model_latents,
        user_latents=user_latents,
        model_mask=positions >= n_card,
        user_mask=positions >= n - n_grid,
    )
