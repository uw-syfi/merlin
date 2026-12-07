"""Haru-4B model wrapper and checkpoint loader (pure PyTorch, zero transformers dependency)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .codec import VibeVoiceCodec
from .config import HaruConfig
from .head import MeanFlowHead
from .qwen3_5 import DeltaState, KVState, Qwen3_5TextModel


class AudioProjector(nn.Module):
    """64-dim audio latent -> LM hidden space."""

    def __init__(self, latent_dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, hidden)
        self.norm = nn.RMSNorm(hidden, eps=1e-6)
        self.fc2 = nn.Linear(hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.norm(self.fc1(x)))


class HaruModel(nn.Module):
    """Full Haru-4B model: Qwen3.5-4B hybrid LM + MeanFlow head + VibeVoice codec."""

    def __init__(self, config: HaruConfig):
        super().__init__()
        self.config = config
        self.lm = Qwen3_5TextModel(config.lm)
        self.lm_head = None
        if not config.lm.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.lm.vocab_size, bias=False)
        self.model_audio_proj = AudioProjector(config.latent_dim, config.hidden_size)
        self.user_audio_proj = AudioProjector(config.latent_dim, config.hidden_size)
        self.head = MeanFlowHead(config.head)
        self.codec = VibeVoiceCodec(config.codec)
        self.register_buffer("latent_scale", torch.ones(()))
        self.register_buffer("latent_bias", torch.zeros(()))
        self.tokenizer = None

    @property
    def device(self) -> torch.device:
        return self.latent_scale.device

    @property
    def dtype(self) -> torch.dtype:
        return self.model_audio_proj.fc1.weight.dtype

    def scale_latents(self, raw: torch.Tensor) -> torch.Tensor:
        return (raw.float() + self.latent_bias.float()) * self.latent_scale.float()

    def unscale_latents(self, normalized: torch.Tensor) -> torch.Tensor:
        return normalized.float() / self.latent_scale.float() - self.latent_bias.float()

    def new_cache(self, batch: int = 1, max_len: int = 4096) -> list[DeltaState | KVState]:
        return self.lm.new_cache(batch=batch, max_len=max_len, device=self.device, dtype=self.dtype)

    def embed(
        self,
        tokens: torch.Tensor,
        model_latents: torch.Tensor | None = None,
        user_latents: torch.Tensor | None = None,
        model_mask: torch.Tensor | None = None,
        user_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.lm.embed_tokens(tokens)
        for proj, latents, mask in (
            (self.model_audio_proj, model_latents, model_mask),
            (self.user_audio_proj, user_latents, user_mask),
        ):
            if latents is None:
                continue
            y = proj(self.scale_latents(latents).to(x.dtype))
            if mask is not None:
                y = y * mask[..., None].to(y.dtype)
            x = x + y
        return x

    def forward(self, embeddings: torch.Tensor, cache: list[DeltaState | KVState]) -> torch.Tensor:
        return self.lm(embeddings, cache)

    @property
    def output_embedding(self) -> torch.Tensor:
        return (self.lm.embed_tokens if self.lm_head is None else self.lm_head).weight

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.output_embedding).float()

    def logits_fp32(self, hidden: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        return hidden.float() @ self.output_embedding[tokens].float().T


def weight_files(directory: Path) -> list[Path]:
    index = directory / "model.safetensors.index.json"
    if not index.is_file():
        return [directory / "model.safetensors"]
    return [directory / name for name in sorted(set(json.loads(index.read_text())["weight_map"].values()))]


def load_safetensors_state(directory: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    state: dict[str, torch.Tensor] = {}
    for file in weight_files(directory):
        state.update(load_file(str(file)))
    return state


def load_tokenizer(directory: str | Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))


def load_haru_cpu(
    checkpoint_dir: str | Path,
    dtype: torch.dtype = torch.bfloat16,
) -> HaruModel:
    """Load a Haru-4B checkpoint on CPU with ``strict=True`` key verification."""
    directory = Path(checkpoint_dir).expanduser()
    config = HaruConfig.from_file(directory / "config.json")
    with torch.device("meta"):
        model = HaruModel(config)
    state = load_safetensors_state(directory)
    # Re-create non-persistent buffers (ScalarEmbed.freqs) before assign=True
    for m in model.modules():
        if hasattr(m, "freqs") and m.freqs.is_meta:
            half = m.freqs.shape[0]
            import math

            freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
            m.register_buffer("freqs", freqs, persistent=False)
    model.load_state_dict(state, strict=True, assign=True)
    if dtype is not None:
        model = model.to(dtype=dtype)
        # Keep scalar buffers float32-compatible and norms/A_log accurate
        model.latent_scale = model.latent_scale.float()
        model.latent_bias = model.latent_bias.float()
    tok_path = directory / "tokenizer.json"
    if tok_path.is_file():
        model.tokenizer = load_tokenizer(directory)
    return model.eval().requires_grad_(False)
