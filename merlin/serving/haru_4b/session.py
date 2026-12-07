"""Reference full-duplex conversation session: one user frame in, one model frame out."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .codec import CodecStream
from .model import HaruModel
from .prompt import build_prompt
from .sampling import DryConfig, DryState, StreamDetokenizer, sample_token

_PREFILL_CHUNK = 512


@dataclass
class DuplexConfig:
    guidance_scale: float = 1.5
    temperature: float = 0.7
    top_k: int = 25
    top_p: float = 1.0
    dry: DryConfig | None = field(default_factory=DryConfig)
    eop_bias: float = 0.0
    speak_first: bool = False
    max_frames: int = 4096
    reference_seconds: float = 180.0
    seed: int | None = None


@dataclass
class Frame:
    audio: np.ndarray  # float32 [frame_samples] at 24 kHz
    token: int
    text: str
    index: int
    seconds: float
    done: bool = False


class DuplexSession:
    """Reference CPU/PyTorch full-duplex session."""

    def __init__(
        self,
        model: HaruModel,
        system_prompt: str = "",
        reference: np.ndarray | torch.Tensor | None = None,
        config: DuplexConfig | None = None,
    ):
        self.model = model
        self.config = config or DuplexConfig()
        self.system_prompt = system_prompt
        cfg = model.config
        self.frame_samples = cfg.frame_samples
        self.pad_id, self.eop_id = cfg.pad_token_id, cfg.eop_token_id
        self._silent = {self.pad_id, self.eop_id}
        self._stream_ids = torch.tensor([self.pad_id, self.eop_id], device=model.device, dtype=torch.long)
        self._banned = sorted(self._silent | ({cfg.eos_token_id} if cfg.eos_token_id is not None else set()))

        self.reference = None
        if reference is not None and len(reference):
            limit = int(self.config.reference_seconds * cfg.sample_rate)
            self.reference = torch.as_tensor(reference, dtype=torch.float32).reshape(-1)[-limit:]

        self.index = 0
        self.prompt_length = 0
        self._generator = torch.Generator(device=model.device)
        self._cache = None
        self._codec = CodecStream(model.codec, batch=1)
        self._token: torch.Tensor | None = None
        self._latent: torch.Tensor | None = None
        self._force_text = 0
        self._dry = DryState(self.config.dry, set(self._banned)) if self.config.dry else None
        self._detokenizer = StreamDetokenizer(model.tokenizer, self._silent)

    @torch.no_grad()
    def start(self) -> Frame:
        started = time.perf_counter()
        model, cfg = self.model, self.config
        if cfg.seed is None:
            self._generator.seed()
        else:
            self._generator.manual_seed(cfg.seed)
        self._codec.reset()
        self._cache = model.new_cache(batch=1, max_len=cfg.max_frames)

        prompt = build_prompt(
            model.config,
            model.codec,
            model.tokenizer,
            self.system_prompt,
            self.reference,
            cfg.speak_first,
            self._generator,
        )
        self._force_text = 1 if cfg.speak_first else 0
        n = prompt.length

        hidden = None
        for s in range(0, n, _PREFILL_CHUNK):
            e = min(n, s + _PREFILL_CHUNK)
            span = slice(s, e)
            embeddings = model.embed(
                prompt.tokens[None, span],
                prompt.model_latents[None, span],
                prompt.user_latents[None, span],
                prompt.model_mask[None, span],
                prompt.user_mask[None, span],
            )
            hidden = model(embeddings, self._cache)[:, -1]
        self.prompt_length = n
        self.index = 0
        return self._emit(hidden, started)

    @torch.no_grad()
    def step(self, user_audio: np.ndarray | torch.Tensor) -> Frame:
        if self._latent is None:
            raise RuntimeError("call start() first")
        started = time.perf_counter()
        model = self.model
        audio = torch.as_tensor(user_audio, dtype=torch.float32).reshape(1, -1)
        if audio.shape[1] != self.frame_samples:
            raise ValueError(f"a user frame is {self.frame_samples} samples, got {audio.shape[1]}")
        user_latent = model.codec.sample(self._codec.encode(audio), self._generator).float()
        embeddings = model.embed(self._token[None], self._latent[None], user_latent)
        hidden = model(embeddings, self._cache)[:, -1]
        return self._emit(hidden, started)

    def _emit(self, hidden: torch.Tensor, started: float) -> Frame:
        model, cfg = self.model, self.config
        logits = model.logits(hidden)
        if self._dry is not None:
            self._dry.apply(logits[0])
        logits[:, self._stream_ids] = model.logits_fp32(hidden, self._stream_ids)
        if cfg.eop_bias:
            logits[:, self.eop_id] += cfg.eop_bias
        if self._force_text > 0:
            logits[:, self._banned] = float("-inf")
            self._force_text -= 1
        token = sample_token(logits, cfg.temperature, cfg.top_k, cfg.top_p, self._generator)

        noise = torch.randn(
            1, model.config.latent_dim, device=hidden.device, dtype=model.dtype, generator=self._generator
        )
        latent = model.unscale_latents(model.head.sample(hidden, noise, cfg.guidance_scale))
        audio = self._codec.decode(latent[None])[0].float().clamp(-1.0, 1.0)

        self._token, self._latent = token, latent
        token_id = int(token)
        if self._dry is not None:
            self._dry.update(token_id)
        frame = Frame(
            audio=audio.cpu().numpy(),
            token=token_id,
            text=self._detokenizer.push(token_id),
            index=self.index,
            seconds=time.perf_counter() - started,
        )
        self.index += 1
        frame.done = self.index >= cfg.max_frames
        return frame
