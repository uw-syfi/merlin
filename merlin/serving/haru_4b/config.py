"""Model configuration for Haru-4B (``config.json`` of a Haru checkpoint)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


def _pick(cls, params: dict[str, Any]):
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in params.items() if k in known})


@dataclass(frozen=True)
class CodecConfig:
    """VibeVoice acoustic codec: 24 kHz waveform <-> 64-dim continuous latents at 7.5 Hz."""

    latent_dim: int = 64
    base_channels: int = 32
    ratios: tuple[int, ...] = (8, 5, 5, 4, 2, 2)
    encoder_depths: tuple[int, ...] = (3, 3, 3, 3, 3, 3, 8)
    decoder_depths: tuple[int, ...] = (8, 3, 3, 3, 3, 3, 3)
    norm_eps: float = 1e-5
    latent_std: float = 0.5

    @property
    def frame_samples(self) -> int:
        samples = 1
        for r in self.ratios:
            samples *= r
        return samples


@dataclass(frozen=True)
class HeadConfig:
    """MeanFlow MLP head: LM hidden state -> next 64-dim audio latent in 1 step."""

    hidden_size: int = 2560
    latent_dim: int = 64
    num_layers: int = 4
    ffn_ratio: float = 3.0
    norm_eps: float = 1e-5
    interval_embed: float = 7.0
    num_steps: int = 1
    guidance_scale: float = 1.5
    guidance_range: tuple[float, float] = (1.0, 2.0)


@dataclass(frozen=True)
class LMConfig:
    """Qwen3.5-4B hybrid text backbone: 24 GatedDeltaNet + 8 full-attention GQA layers."""

    model_type: str = "qwen3_5_text"
    vocab_size: int = 248320
    hidden_size: int = 2560
    intermediate_size: int = 9216
    num_hidden_layers: int = 32
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    hidden_act: str = "silu"
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    attention_bias: bool = False
    attn_output_gate: bool = True
    full_attention_interval: int = 4
    layer_types: tuple[str, ...] = tuple(
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(32)
    )
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    mamba_ssm_dtype: str = "float32"
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    tie_word_embeddings: bool = True
    eos_token_id: int | None = 248044

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def linear_key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def linear_value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def linear_conv_dim(self) -> int:
        return 2 * self.linear_key_dim + self.linear_value_dim

    @property
    def num_linear_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == "linear_attention")

    @property
    def num_full_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == "full_attention")

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> "LMConfig":
        p = dict(params)
        rope = p.pop("rope_parameters", None) or {}
        if "rope_theta" in rope and "rope_theta" not in p:
            p["rope_theta"] = float(rope["rope_theta"])
        if "partial_rotary_factor" in rope and "partial_rotary_factor" not in p:
            p["partial_rotary_factor"] = float(rope["partial_rotary_factor"])
        if "layer_types" in p:
            p["layer_types"] = tuple(p["layer_types"])
        elif "num_hidden_layers" in p:
            n = int(p["num_hidden_layers"])
            interval = int(p.get("full_attention_interval", 4))
            p["layer_types"] = tuple(
                "full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(n)
            )
        return _pick(cls, p)


@dataclass(frozen=True)
class HaruConfig:
    """Complete Haru-4B configuration."""

    sample_rate: int = 24_000
    frame_samples: int = 3200
    latent_dim: int = 64
    pad_token_id: int = 248076
    eop_token_id: int = 248071
    dtype: str = "bfloat16"
    lm: LMConfig = field(default_factory=LMConfig)
    codec: CodecConfig = field(default_factory=CodecConfig)
    head: HeadConfig = field(default_factory=HeadConfig)

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.frame_samples

    @property
    def hidden_size(self) -> int:
        return self.lm.hidden_size

    @property
    def eos_token_id(self) -> int | None:
        return self.lm.eos_token_id

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> "HaruConfig":
        if params.get("model_type", "haru") != "haru":
            raise ValueError(f"not a Haru checkpoint (model_type={params.get('model_type')!r})")
        p = dict(params)
        lm = LMConfig.from_dict(dict(p.pop("lm", {})))
        codec_d = dict(p.pop("codec", {}))
        head_d = dict(p.pop("head", {}))
        for key in ("ratios", "encoder_depths", "decoder_depths"):
            if key in codec_d:
                codec_d[key] = tuple(codec_d[key])
        if "guidance_range" in head_d:
            head_d["guidance_range"] = tuple(head_d["guidance_range"])
        codec = _pick(CodecConfig, codec_d)
        head = _pick(HeadConfig, head_d)
        cfg = _pick(cls, {**p, "lm": lm, "codec": codec, "head": head})
        if cfg.codec.frame_samples != cfg.frame_samples:
            raise ValueError(
                f"codec ratios product ({cfg.codec.frame_samples}) != frame_samples ({cfg.frame_samples})"
            )
        return cfg

    @classmethod
    def from_file(cls, path: str | Path) -> "HaruConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def tiny(cls) -> "HaruConfig":
        """Small Haru config for fast weightless CPU unit tests."""
        lm = LMConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
            linear_conv_kernel_dim=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            partial_rotary_factor=0.25,
            rope_theta=10_000.0,
            eos_token_id=2,
        )
        codec = CodecConfig(
            latent_dim=16,
            base_channels=4,
            ratios=(4, 2, 2),
            encoder_depths=(1, 1, 1, 1),
            decoder_depths=(1, 1, 1, 1),
        )
        head = HeadConfig(
            hidden_size=64,
            latent_dim=16,
            num_layers=2,
            ffn_ratio=2.0,
        )
        return cls(
            sample_rate=1600,
            frame_samples=16,
            latent_dim=16,
            pad_token_id=0,
            eop_token_id=1,
            lm=lm,
            codec=codec,
            head=head,
        )
