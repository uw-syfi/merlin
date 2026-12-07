"""VibeVoice causal acoustic codec: 24 kHz waveform <-> 64-dim continuous latents at 7.5 Hz.

Every convolutional layer takes and returns its explicit left context, so encoding or decoding
one 3200-sample frame at a time produces the exact same output as processing a whole clip.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .config import CodecConfig

CodecState = list[torch.Tensor]


class CodecRMSNorm(nn.Module):
    """RMSNorm over the last dimension computed in float32."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.rms_norm(x.float(), (x.shape[-1],), eps=self.eps).to(x.dtype)
        return y * self.weight


class CausalConv1d(nn.Module):
    """Causal Conv1d over ``[B, C, T]`` with explicit left-context state."""

    def __init__(self, in_channels: int, out_channels: int, kernel: int, stride: int = 1, groups: int = 1):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, kernel))
        self.bias = nn.Parameter(torch.empty(out_channels))
        self.in_channels = in_channels
        self.stride = stride
        self.groups = groups
        self.context = kernel - stride

    def state_shape(self) -> tuple[int, int]:
        return (self.in_channels, self.context)

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tail = x.shape[-1] % self.stride
        if tail:
            x = F.pad(x, (0, self.stride - tail))
        x = torch.cat([state, x], dim=-1)
        new_state = x[..., x.shape[-1] - self.context :].contiguous()
        k = self.weight.shape[-1]
        if self.groups == self.in_channels and self.stride == 1:
            # Depthwise causal conv: exact shift-multiply-add avoids slow grouped conv1d lowering on Neuron.
            t_out = x.shape[-1] - (k - 1)
            w = self.weight[:, 0, :]  # [C, K]
            y = x[..., 0:t_out] * w[:, 0:1]
            for ki in range(1, k):
                y = y + x[..., ki : ki + t_out] * w[:, ki : ki + 1]
            y = y + self.bias[:, None]
            return y, new_state
        if self.groups == 1 and k == 2 * self.stride:
            # Exact matmul + overlap-add for kernel = 2 * stride downsampling (dual of CausalConvTranspose1d).
            b, c_in, total_t = x.shape
            s = self.stride
            n_blk = total_t // s
            x_blk = x.reshape(b, c_in, n_blk, s).permute(0, 2, 1, 3).reshape(b, n_blk, c_in * s)
            w0 = self.weight[:, :, :s].reshape(self.weight.shape[0], c_in * s)
            w1 = self.weight[:, :, s:].reshape(self.weight.shape[0], c_in * s)
            h = F.linear(x_blk, torch.cat([w0, w1], dim=0))
            h0, h1 = h.chunk(2, dim=-1)
            y = (h0[:, :-1] + h1[:, 1:] + self.bias).transpose(1, 2)
            return y, new_state
        y = F.conv1d(x, self.weight, self.bias, stride=self.stride, groups=self.groups)
        return y, new_state


class CausalConvTranspose1d(nn.Module):
    """Causal ConvTranspose1d with ``kernel = 2 * stride`` and overlap-add tail state."""

    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_channels, out_channels, 2 * stride))
        self.bias = nn.Parameter(torch.empty(out_channels))
        self.out_channels = out_channels
        self.stride = stride

    def state_shape(self) -> tuple[int, int]:
        return (self.out_channels, self.stride)

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Exact matmul + overlap-add formulation for kernel = 2 * stride.
        # Equivalent to F.conv_transpose1d(x, weight, stride=stride) + causal tail overlap,
        # and avoids neuronx-cc internal error NCC_IDLO901 on F.conv_transpose1d at B > 1.
        b, c_in, t_in = x.shape
        s = self.stride
        c_out = self.out_channels
        w_mat = self.weight.permute(0, 2, 1).reshape(c_in, 2 * s * c_out)
        y = torch.matmul(x.transpose(1, 2), w_mat).reshape(b, t_in, 2, s, c_out)
        half0 = y[:, :, 0]
        half1 = y[:, :, 1]
        state_t = state.transpose(1, 2).unsqueeze(1)
        prev_tail = state_t if t_in == 1 else torch.cat([state_t, half1[:, :-1]], dim=1)
        out = (half0 + prev_tail).reshape(b, t_in * s, c_out).transpose(1, 2) + self.bias[:, None]
        new_state = half1[:, -1].transpose(1, 2).contiguous()
        return out, new_state


class CodecBlock(nn.Module):
    """Depthwise causal conv mixer + GELU MLP with scaled residuals."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.norm = CodecRMSNorm(dim, eps)
        self.conv = CausalConv1d(dim, dim, 7, groups=dim)
        self.gamma = nn.Parameter(torch.ones(dim))
        self.ffn_norm = CodecRMSNorm(dim, eps)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)
        self.ffn_gamma = nn.Parameter(torch.ones(dim))

    def state_shape(self) -> tuple[int, int]:
        return self.conv.state_shape()

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y, state = self.conv(self.norm(x.transpose(1, 2)).transpose(1, 2), state)
        x = x + y * self.gamma[:, None]
        h = self.fc2(F.gelu(self.fc1(self.ffn_norm(x.transpose(1, 2)))))
        return x + (h * self.ffn_gamma).transpose(1, 2), state


class _CodecStack(nn.Module):
    def sequence(self) -> list[nn.Module]:
        raise NotImplementedError

    def init_state(self, batch: int, device=None, dtype=None) -> CodecState:
        ref = self.head.weight
        device = device or ref.device
        dtype = dtype or ref.dtype
        return [torch.zeros(batch, *m.state_shape(), device=device, dtype=dtype) for m in self.sequence()]

    def run(self, x: torch.Tensor, state: CodecState) -> tuple[torch.Tensor, CodecState]:
        new_state = []
        for module, s in zip(self.sequence(), state, strict=True):
            x, s = module(x, s)
            new_state.append(s)
        return x, new_state


class Encoder(_CodecStack):
    """``[B, 1, T]`` audio -> ``[B, T / frame_samples, latent_dim]`` latent means."""

    def __init__(self, config: CodecConfig):
        super().__init__()
        c = config.base_channels
        strides = config.ratios[::-1]
        self.stem = CausalConv1d(1, c, 7)
        self.down = nn.ModuleList(
            CausalConv1d(c << i, c << (i + 1), 2 * s, stride=s) for i, s in enumerate(strides)
        )
        self.stages = nn.ModuleList(
            nn.ModuleList(CodecBlock(c << i, config.norm_eps) for _ in range(depth))
            for i, depth in enumerate(config.encoder_depths)
        )
        self.head = CausalConv1d(c << len(strides), config.latent_dim, 7)
        self._sequence: list[nn.Module] | None = None

    def sequence(self) -> list[nn.Module]:
        if self._sequence is None:
            seq: list[nn.Module] = []
            for i, stage in enumerate(self.stages):
                seq.append(self.stem if i == 0 else self.down[i - 1])
                seq.extend(stage)
            self._sequence = [*seq, self.head]
        return self._sequence

    def forward(self, audio: torch.Tensor, state: CodecState) -> tuple[torch.Tensor, CodecState]:
        x, state = self.run(audio, state)
        return x.transpose(1, 2), state


class Decoder(_CodecStack):
    """``[B, T, latent_dim]`` latents -> ``[B, T * frame_samples]`` audio."""

    def __init__(self, config: CodecConfig):
        super().__init__()
        n = len(config.ratios)
        c = config.base_channels
        self.stem = CausalConv1d(config.latent_dim, c << n, 7)
        self.up = nn.ModuleList(
            CausalConvTranspose1d(c << (n - i), c << (n - i - 1), s) for i, s in enumerate(config.ratios)
        )
        self.stages = nn.ModuleList(
            nn.ModuleList(CodecBlock(c << (n - i), config.norm_eps) for _ in range(depth))
            for i, depth in enumerate(config.decoder_depths)
        )
        self.head = CausalConv1d(c, 1, 7)
        self._sequence: list[nn.Module] | None = None

    def sequence(self) -> list[nn.Module]:
        if self._sequence is None:
            seq: list[nn.Module] = []
            for i, stage in enumerate(self.stages):
                seq.append(self.stem if i == 0 else self.up[i - 1])
                seq.extend(stage)
            self._sequence = [*seq, self.head]
        return self._sequence

    def forward(self, latents: torch.Tensor, state: CodecState) -> tuple[torch.Tensor, CodecState]:
        x, state = self.run(latents.transpose(1, 2), state)
        return x[:, 0], state


class VibeVoiceCodec(nn.Module):
    def __init__(self, config: CodecConfig):
        super().__init__()
        self.config = config
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)

    @property
    def dtype(self) -> torch.dtype:
        return self.encoder.head.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.encoder.head.weight.device

    def sample(self, mean: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """Sample latents around ``mean [B, T, D]`` (one noise scale per batch row)."""
        scale = torch.randn(mean.shape[0], 1, 1, device=mean.device, dtype=mean.dtype, generator=generator)
        noise = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
        return mean + scale * (self.config.latent_std / 0.8) * noise

    @torch.no_grad()
    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        """Whole clip ``[T]`` or ``[B, T]`` -> latent means ``[B, ceil(T / frame_samples), D]``."""
        audio = audio.reshape(-1, audio.shape[-1]) if audio.dim() > 1 else audio[None]
        x = audio.to(self.device, self.dtype)[:, None]
        mean, _ = self.encoder(x, self.encoder.init_state(x.shape[0]))
        return mean

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Whole sequence ``[B, T, D]`` -> audio ``[B, T * frame_samples]``."""
        x = latents.to(self.device, self.dtype)
        audio, _ = self.decoder(x, self.decoder.init_state(x.shape[0]))
        return audio


class CodecStream:
    """Streaming frame-by-frame encode and decode for ``batch`` parallel sessions."""

    def __init__(self, codec: VibeVoiceCodec, batch: int = 1):
        self.codec = codec
        self.batch = batch
        self.encoder_state = codec.encoder.init_state(batch)
        self.decoder_state = codec.decoder.init_state(batch)

    def reset(self, rows: torch.Tensor | None = None) -> None:
        for state in (*self.encoder_state, *self.decoder_state):
            if rows is None:
                state.zero_()
            else:
                state[rows] = 0

    @torch.no_grad()
    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        """``[B, n * frame_samples]`` -> latent means ``[B, n, D]``."""
        if audio.shape[-1] == 0 or audio.shape[-1] % self.codec.config.frame_samples:
            raise ValueError("streaming encode takes whole frames")
        x = audio.to(self.codec.device, self.codec.dtype)[:, None]
        mean, self.encoder_state = self.codec.encoder(x, self.encoder_state)
        return mean

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """``[B, n, D]`` -> audio ``[B, n * frame_samples]``."""
        x = latents.to(self.codec.device, self.codec.dtype)
        audio, self.decoder_state = self.codec.decoder(x, self.decoder_state)
        return audio
