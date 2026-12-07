"""Audio I/O utilities for Haru-4B (mono float32 at 24 kHz)."""

from __future__ import annotations

import io
import math
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 24_000
_SILENCE_DBFS = -45.0
_SILENCE_MARGIN_SECONDS = 0.2


def _resample(mono: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return mono.astype(np.float32)
    from scipy.signal import resample_poly

    g = math.gcd(source_rate, target_rate)
    return resample_poly(mono, target_rate // g, source_rate // g).astype(np.float32)


def decode_wav_bytes(data: bytes, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode PCM WAV bytes to mono float32 at ``sample_rate``."""
    with wave.open(io.BytesIO(data), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sw == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported WAV sample width: {sw}")
    if nch > 1:
        pcm = pcm.reshape(-1, nch).mean(axis=1)
    return _resample(pcm, sr, sample_rate)


def encode_wav_bytes(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode mono float32 ``[-1, 1]`` audio to 16-bit PCM WAV bytes."""
    pcm = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    int16 = (pcm * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())
    return buf.getvalue()


def load_wav(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    return decode_wav_bytes(Path(path).read_bytes(), sample_rate)


def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    Path(path).write_bytes(encode_wav_bytes(audio, sample_rate))


def trim_silence(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    window = sample_rate // 50
    count = audio.shape[0] // window
    if count == 0:
        return audio
    rms = np.sqrt(np.mean(audio[: count * window].reshape(count, window) ** 2, axis=1) + 1e-12)
    voiced = np.flatnonzero(20.0 * np.log10(rms) > _SILENCE_DBFS)
    if voiced.size == 0:
        return audio[:0]
    margin = int(_SILENCE_MARGIN_SECONDS * sample_rate)
    start = max(0, int(voiced[0]) * window - margin)
    end = min(audio.shape[0], (int(voiced[-1]) + 1) * window + margin)
    return audio[start:end]


def prepare_reference(audio: np.ndarray, max_seconds: float = 180.0, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    trimmed = trim_silence(np.asarray(audio, dtype=np.float32), sample_rate)
    return trimmed[-int(max_seconds * sample_rate) :]


def pcm16_to_float32(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def float32_to_pcm16(audio: np.ndarray) -> bytes:
    pcm = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return (pcm * 32767.0).astype("<i2").tobytes()
