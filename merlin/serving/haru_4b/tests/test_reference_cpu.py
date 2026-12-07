"""Weightless Tier-1 CPU unit tests for Haru-4B reference components."""

from __future__ import annotations

import numpy as np
import torch

from merlin.serving.haru_4b.audio import decode_wav_bytes, encode_wav_bytes, float32_to_pcm16, pcm16_to_float32
from merlin.serving.haru_4b.codec import CodecStream, VibeVoiceCodec
from merlin.serving.haru_4b.config import HaruConfig
from merlin.serving.haru_4b.head import MeanFlowHead
from merlin.serving.haru_4b.model import HaruModel
from merlin.serving.haru_4b.sampling import DryConfig, DryState, sample_token
from merlin.serving.haru_4b.session import DuplexConfig, DuplexSession


def _init_weights(model: torch.nn.Module, seed: int = 0) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name or "gamma" in name or "A_log" in name or "dt_bias" in name:
                p.normal_(0.0, 0.05, generator=g)
            else:
                p.normal_(0.0, 0.02, generator=g)


def test_config_tiny_and_defaults():
    cfg = HaruConfig()
    assert cfg.frame_samples == 3200
    assert cfg.frame_rate == 7.5
    assert cfg.lm.num_hidden_layers == 32
    assert cfg.lm.num_linear_layers == 24
    assert cfg.lm.num_full_layers == 8
    assert cfg.lm.rotary_dim == 64

    tiny = HaruConfig.tiny()
    assert tiny.codec.frame_samples == tiny.frame_samples == 16


def test_codec_streaming_matches_whole_clip():
    torch.manual_seed(0)
    cfg = HaruConfig.tiny().codec
    codec = VibeVoiceCodec(cfg).eval()
    _init_weights(codec, seed=1)

    n_frames = 5
    audio = torch.randn(2, n_frames * cfg.frame_samples)
    whole_latents = codec.encode(audio)
    whole_audio = codec.decode(whole_latents)

    stream = CodecStream(codec, batch=2)
    lat_chunks = []
    aud_chunks = []
    for i in range(n_frames):
        s = i * cfg.frame_samples
        e = s + cfg.frame_samples
        lat = stream.encode(audio[:, s:e])
        lat_chunks.append(lat)
        aud_chunks.append(stream.decode(lat))

    stream_latents = torch.cat(lat_chunks, dim=1)
    stream_audio = torch.cat(aud_chunks, dim=1)

    assert torch.allclose(whole_latents, stream_latents, atol=1e-5, rtol=1e-4)
    assert torch.allclose(whole_audio, stream_audio, atol=1e-5, rtol=1e-4)


def test_qwen3_5_prefill_matches_stepwise():
    cfg = HaruConfig.tiny()
    model = HaruModel(cfg).eval()
    _init_weights(model, seed=2)

    b, t = 2, 6
    torch.manual_seed(3)
    embeds = torch.randn(b, t, cfg.hidden_size)

    cache_prefill = model.new_cache(batch=b, max_len=32)
    h_prefill = model(embeds, cache_prefill)

    cache_step = model.new_cache(batch=b, max_len=32)
    h_steps = [model(embeds[:, i : i + 1], cache_step) for i in range(t)]
    h_step = torch.cat(h_steps, dim=1)

    assert torch.allclose(h_prefill, h_step, atol=1e-4, rtol=1e-3)


def test_meanflow_head_deterministic():
    cfg = HaruConfig.tiny().head
    head = MeanFlowHead(cfg).eval()
    _init_weights(head, seed=4)

    hidden = torch.randn(2, cfg.hidden_size)
    noise = torch.randn(2, cfg.latent_dim)
    out1 = head.sample(hidden, noise, guidance=1.5)
    out2 = head.sample(hidden, noise, guidance=1.5)
    assert out1.shape == (2, cfg.latent_dim)
    assert torch.equal(out1, out2)


def test_dry_and_sampling():
    dry = DryState(DryConfig(allowed_length=1), exempt={0, 1})
    for tok in [10, 20, 30, 10]:
        dry.update(tok)
    assert 20 in dry.penalties
    logits = torch.zeros(1, 64)
    logits[0, 5] = 10.0
    assert int(sample_token(logits, temperature=0.0)[0]) == 5


def test_duplex_session_end_to_end():
    cfg = HaruConfig.tiny()
    model = HaruModel(cfg).eval()
    _init_weights(model, seed=5)

    ref = np.zeros(cfg.frame_samples * 2, dtype=np.float32)
    session = DuplexSession(
        model,
        system_prompt="",
        reference=ref,
        config=DuplexConfig(temperature=0.0, speak_first=True, max_frames=8, seed=42),
    )
    f0 = session.start()
    assert f0.audio.shape == (cfg.frame_samples,)
    assert f0.index == 0

    user = np.zeros(cfg.frame_samples, dtype=np.float32)
    f1 = session.step(user)
    assert f1.audio.shape == (cfg.frame_samples,)
    assert f1.index == 1


def test_audio_wav_and_pcm16_roundtrip():
    t = np.linspace(0, 0.1, 2400, dtype=np.float32)
    sig = 0.5 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    wav = encode_wav_bytes(sig, sample_rate=24000)
    dec = decode_wav_bytes(wav, sample_rate=24000)
    assert dec.shape == sig.shape
    assert np.max(np.abs(dec - sig)) < 2e-4

    pcm = float32_to_pcm16(sig)
    back = pcm16_to_float32(pcm)
    assert np.max(np.abs(back - sig)) < 2e-4


def test_nki_codec_weight_packing():
    from merlin.serving.haru_4b.codec import CodecBlock
    from merlin.serving.haru_4b.neuron.codec import _supports_nki_codec
    from merlin.serving.haru_4b.neuron.nki_codec import pack_stage3_c256_weights, pack_stage3_weights

    assert _supports_nki_codec(HaruConfig().codec) is True
    assert _supports_nki_codec(HaruConfig.tiny().codec) is False

    for c in (32, 64, 128):
        g = 128 // c
        n_h = (4 * c) // 128
        blocks = [CodecBlock(c, 1e-5).eval() for _ in range(3)]
        packed = pack_stage3_weights(blocks)
        assert len(packed) == 11
        ones_blk, norm_w, conv_w, conv_b, gamma, ffn_norm_w, w1_blk, b1, w2_blk, b2, ffn_gamma = packed
        assert ones_blk.shape == (128, 128)
        assert int(ones_blk.sum().item()) == g * c * c
        assert norm_w.shape == (128, 3)
        assert conv_w.shape == (128, 3, 7)
        assert w1_blk.shape == (128, 3, g, n_h, 128)
        assert b1.shape == (128, 3, n_h)
        assert w2_blk.shape == (128, 3, g, n_h, 128)
        assert b2.shape == (128, 3)
        assert ffn_gamma.shape == (128, 3)

    blocks256 = [CodecBlock(256, 1e-5).eval() for _ in range(3)]
    packed256 = pack_stage3_c256_weights(blocks256)
    assert len(packed256) == 10
    assert packed256[5].shape == (128, 3, 2, 8, 128)
    assert packed256[7].shape == (128, 3, 8, 2, 128)
