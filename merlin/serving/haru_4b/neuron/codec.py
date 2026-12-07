"""Compiled Trainium2 VibeVoice causal audio codec (single-frame batched encode & decode).

When running on Trainium2 with standard VibeVoice depths ``(3,3,3,3,3,3,8)`` / ``(8,3,3,3,3,3,3)``
and ``base_channels=32``, Stages 0..3 (``C in {32, 64, 128, 256}``, ``T in {3200, 1600, 800, 200}``)
execute via the fused LNC=2 NKI 3-block kernels in :mod:`.nki_codec` (fusing all 3 consecutive
``CodecBlock``s per stage in SBUF with zero transposes and zero intermediate HBM spills).
"""

from __future__ import annotations

import torch
from torch import nn

from ..codec import VibeVoiceCodec
from ..config import CodecConfig
from .nki_codec import (
    is_nki_codec_available,
    pack_stage3_c256_weights,
    pack_stage3_weights,
    run_nki_codec_stage3,
    run_nki_codec_stage3_c256,
)
from .runtime import compile_fn

BF16 = torch.bfloat16


class _EncodeFrameModule(nn.Module):
    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, audio: torch.Tensor, *states: torch.Tensor):
        mean, new_states = self.encoder(audio, list(states))
        return (mean, *new_states)


class _DecodeFrameModule(nn.Module):
    def __init__(self, decoder: nn.Module):
        super().__init__()
        self.decoder = decoder

    def forward(self, latents: torch.Tensor, *states: torch.Tensor):
        audio, new_states = self.decoder(latents, list(states))
        return (audio, *new_states)


class _EncodeNKIModule(nn.Module):
    """VibeVoice Encoder using fused LNC=2 NKI 3-block kernels for Stages 0..3 (C=32..256)."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        # Pack weights for Stages 0 (C=32), 1 (C=64), 2 (C=128), 3 (C=256)
        for si in range(4):
            packed = (
                pack_stage3_c256_weights(encoder.stages[si])
                if si == 3
                else pack_stage3_weights(encoder.stages[si])
            )
            for wi, t in enumerate(packed):
                self.register_buffer(f"s{si}_w{wi}", t, persistent=False)

    def _stage_weights(self, si: int) -> tuple[torch.Tensor, ...]:
        n = 10 if si == 3 else 11
        return tuple(getattr(self, f"s{si}_w{wi}") for wi in range(n))

    def forward(self, audio: torch.Tensor, *states: torch.Tensor):
        enc = self.encoder
        new_states: list[torch.Tensor] = []
        idx = 0

        # Stem: [B, 1, 3200] -> [B, 32, 3200]
        x, s = enc.stem(audio, states[idx])
        new_states.append(s)
        idx += 1

        # Stages 0, 1, 2 (C=32, 64, 128) via fused NKI stage3 kernel
        for si in range(3):
            st3 = torch.stack([states[idx], states[idx + 1], states[idx + 2]], dim=1).contiguous()
            x, st3_out = run_nki_codec_stage3(x, st3, *self._stage_weights(si))
            new_states.extend(t.contiguous() for t in st3_out.unbind(dim=1))
            idx += 3
            x, s = enc.down[si](x, states[idx])
            new_states.append(s)
            idx += 1

        # Stage 3 (C=256, T=200) via fused NKI c256 kernel
        b, _, t3 = x.shape
        st3_256 = torch.stack([states[idx], states[idx + 1], states[idx + 2]], dim=1).reshape(b, 3, 2, 128, 6).contiguous()
        x256, st3_out = run_nki_codec_stage3_c256(x.reshape(b, 2, 128, t3).contiguous(), st3_256, *self._stage_weights(3))
        x = x256.reshape(b, 256, t3)
        new_states.extend(t.contiguous() for t in st3_out.reshape(b, 3, 256, 6).unbind(dim=1))
        idx += 3
        x, s = enc.down[3](x, states[idx])
        new_states.append(s)
        idx += 1

        # Stages 4 (C=512, T=40), 5 (C=1024, T=8), 6 (C=2048, T=1) + head
        for si in range(4, len(enc.stages)):
            for blk in enc.stages[si]:
                x, s = blk(x, states[idx])
                new_states.append(s)
                idx += 1
            if si < len(enc.down):
                x, s = enc.down[si](x, states[idx])
                new_states.append(s)
                idx += 1

        x, s = enc.head(x, states[idx])
        new_states.append(s)
        return (x.transpose(1, 2), *new_states)


class _DecodeNKIModule(nn.Module):
    """VibeVoice Decoder using fused LNC=2 NKI 3-block kernels for Stages 3..6 (C=256..32)."""

    def __init__(self, decoder: nn.Module):
        super().__init__()
        self.decoder = decoder
        # Decoder stages: 0 (C=2048), 1 (C=1024), 2 (C=512), 3 (C=256), 4 (C=128), 5 (C=64), 6 (C=32)
        for si in range(3, 7):
            packed = (
                pack_stage3_c256_weights(decoder.stages[si])
                if si == 3
                else pack_stage3_weights(decoder.stages[si])
            )
            for wi, t in enumerate(packed):
                self.register_buffer(f"s{si}_w{wi}", t, persistent=False)

    def _stage_weights(self, si: int) -> tuple[torch.Tensor, ...]:
        n = 10 if si == 3 else 11
        return tuple(getattr(self, f"s{si}_w{wi}") for wi in range(n))

    def forward(self, latents: torch.Tensor, *states: torch.Tensor):
        dec = self.decoder
        new_states: list[torch.Tensor] = []
        idx = 0

        # Stem + Stages 0 (C=2048, T=1), 1 (C=1024, T=8), 2 (C=512, T=40) + up[0..2]
        x, s = dec.stem(latents.transpose(1, 2), states[idx])
        new_states.append(s)
        idx += 1

        for si in range(3):
            for blk in dec.stages[si]:
                x, s = blk(x, states[idx])
                new_states.append(s)
                idx += 1
            x, s = dec.up[si](x, states[idx])
            new_states.append(s)
            idx += 1

        # Stage 3 (C=256, T=200) via fused NKI c256 kernel
        b, _, t3 = x.shape
        st3_256 = torch.stack([states[idx], states[idx + 1], states[idx + 2]], dim=1).reshape(b, 3, 2, 128, 6).contiguous()
        x256, st3_out = run_nki_codec_stage3_c256(x.reshape(b, 2, 128, t3).contiguous(), st3_256, *self._stage_weights(3))
        x = x256.reshape(b, 256, t3)
        new_states.extend(t.contiguous() for t in st3_out.reshape(b, 3, 256, 6).unbind(dim=1))
        idx += 3
        x, s = dec.up[3](x, states[idx])
        new_states.append(s)
        idx += 1

        # Stages 4 (C=128, T=800), 5 (C=64, T=1600), 6 (C=32, T=3200) via fused NKI stage3 kernel
        for si in (4, 5, 6):
            st3 = torch.stack([states[idx], states[idx + 1], states[idx + 2]], dim=1).contiguous()
            x, st3_out = run_nki_codec_stage3(x, st3, *self._stage_weights(si))
            new_states.extend(t.contiguous() for t in st3_out.unbind(dim=1))
            idx += 3
            if si < 6:
                x, s = dec.up[si](x, states[idx])
                new_states.append(s)
                idx += 1

        x, s = dec.head(x, states[idx])
        new_states.append(s)
        return (x[:, 0], *new_states)


def _supports_nki_codec(cfg: CodecConfig) -> bool:
    return (
        cfg.base_channels == 32
        and list(cfg.ratios) == [8, 5, 5, 4, 2, 2]
        and list(cfg.encoder_depths[:4]) == [3, 3, 3, 3]
        and list(cfg.decoder_depths[3:7]) == [3, 3, 3, 3]
    )


class NeuronVibeVoiceCodec:
    """Static-shape compiled VibeVoice streaming encoder + decoder for batch size ``B``."""

    def __init__(
        self,
        cfg: CodecConfig,
        state_dict: dict[str, torch.Tensor],
        dev: torch.device,
        batch_size: int = 1,
        compile_graphs: bool = True,
        use_nki: bool = True,
    ):
        self.cfg = cfg
        self.dev = dev
        self.batch_size = batch_size

        codec = VibeVoiceCodec(cfg)
        codec_state = {k[len("codec.") :]: v.to(BF16) for k, v in state_dict.items() if k.startswith("codec.")}
        codec.load_state_dict(codec_state, strict=True, assign=True)
        codec.eval().requires_grad_(False)

        self.use_nki = bool(
            use_nki and compile_graphs and dev.type == "neuron" and is_nki_codec_available() and _supports_nki_codec(cfg)
        )

        if self.use_nki:
            # Pack NKI stage weights on CPU before moving modules to Neuron (avoids eager BF16->FP32 cast on device).
            self._enc_mod = _EncodeNKIModule(codec.encoder).eval()
            self._dec_mod = _DecodeNKIModule(codec.decoder).eval()
            self.codec = codec.to(dev)
            self._enc_mod = self._enc_mod.to(dev)
            self._dec_mod = self._dec_mod.to(dev)
            self._enc_fn = compile_fn(self._enc_mod)
            self._dec_fn = compile_fn(self._dec_mod)
        elif compile_graphs and dev.type == "neuron":
            self.codec = codec.to(dev)
            self._enc_mod = _EncodeFrameModule(self.codec.encoder).eval()
            self._dec_mod = _DecodeFrameModule(self.codec.decoder).eval()
            self._enc_fn = compile_fn(self._enc_mod)
            self._dec_fn = compile_fn(self._dec_mod)
        else:
            self.codec = codec.to(dev)
            self._enc_mod = _EncodeFrameModule(self.codec.encoder).eval()
            self._dec_mod = _DecodeFrameModule(self.codec.decoder).eval()
            self._enc_fn = self._enc_mod
            self._dec_fn = self._dec_mod

    def init_states(self, batch_size: int | None = None) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        b = batch_size or self.batch_size
        enc_st = self.codec.encoder.init_state(b, device=self.dev, dtype=BF16)
        dec_st = self.codec.decoder.init_state(b, device=self.dev, dtype=BF16)
        return enc_st, dec_st

    @torch.inference_mode()
    def encode_frame(
        self, audio: torch.Tensor, enc_state: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """``audio [B, frame_samples]`` -> ``(mean [B, 1, 64] BF16, new_enc_state)``."""
        if audio.device.type == "neuron":
            x = audio
        else:
            x = audio[:, None, :].to(BF16).contiguous().to(self.dev)
        out = self._enc_fn(x, *enc_state)
        return out[0], list(out[1:])

    @torch.inference_mode()
    def decode_frame(
        self, latents: torch.Tensor, dec_state: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """``latents [B, 1, 64]`` -> ``(audio [B, frame_samples] BF16, new_dec_state)``."""
        if latents.device.type == "neuron":
            x = latents
        else:
            x = latents.to(BF16).contiguous().to(self.dev)
        out = self._dec_fn(x, *dec_state)
        return out[0], list(out[1:])
