"""CLI full-duplex client and offline wav-to-wav harness for Haru-4B.

Modes:
  - ``--mode offline``: Run a user WAV (or synthetic silence/tone) + optional reference WAV
    directly against the Trainium2 (or CPU) engine and write ``--out-wav`` + transcript + metrics.
  - ``--mode ws``: Stream a WAV over WebSocket to a running ``merlin.serving.haru_4b.server``,
    optionally spawning ``--concurrency N`` simultaneous full-duplex calls.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import statistics
import time
from pathlib import Path

import aiohttp
import numpy as np

from .audio import SAMPLE_RATE, float32_to_pcm16, load_wav, pcm16_to_float32, prepare_reference, save_wav
from .server import KIND_AUDIO, KIND_CONTROL, KIND_HANDSHAKE, KIND_TEXT, decode_ws_msg, encode_ws_msg
from .session import DuplexConfig


def _load_or_synth_user_audio(path: str, n_frames: int, frame_samples: int) -> np.ndarray:
    if path:
        wav = load_wav(path, sample_rate=SAMPLE_RATE)
        target = n_frames * frame_samples if n_frames > 0 else int(np.ceil(len(wav) / frame_samples) * frame_samples)
        if len(wav) < target:
            wav = np.pad(wav, (0, target - len(wav)))
        return wav[:target].astype(np.float32)
    return np.zeros(n_frames * frame_samples, dtype=np.float32)


def run_offline(args: argparse.Namespace) -> None:
    ref = prepare_reference(load_wav(args.reference_wav, SAMPLE_RATE)) if args.reference_wav else None
    cfg = DuplexConfig(
        guidance_scale=args.guidance_scale,
        temperature=args.temperature,
        speak_first=args.speak_first,
        max_frames=args.frames + 256,
        seed=args.seed,
    )

    if args.backend == "neuron":
        from .neuron.engine import HaruNeuronEngine

        eng = HaruNeuronEngine(args.checkpoint, batch_size=1, max_seq=args.max_seq, compile_graphs=True)
        warm_s = eng.warmup()
        print(f"[offline] Neuron engine warmed up in {warm_s:.2f}s")
        user_wav = _load_or_synth_user_audio(args.user_wav, args.frames, eng.cfg.frame_samples)
        n_frames = len(user_wav) // eng.cfg.frame_samples

        f0 = eng.start_session(0, "offline", system_prompt=args.system_prompt, reference=ref, config=cfg)
        out_audio = [f0.audio]
        text_parts = [f0.text]
        step_ms: list[float] = []
        for i in range(n_frames):
            chunk = user_wav[i * eng.cfg.frame_samples : (i + 1) * eng.cfg.frame_samples]
            fr = eng.step_batch({0: chunk})[0]
            out_audio.append(fr.audio)
            text_parts.append(fr.text)
            step_ms.append(fr.seconds * 1e3)
            if fr.done:
                break
        eng.release_slot(0)
    else:
        from .model import load_haru_cpu
        from .session import DuplexSession

        model = load_haru_cpu(args.checkpoint)
        user_wav = _load_or_synth_user_audio(args.user_wav, args.frames, model.config.frame_samples)
        n_frames = len(user_wav) // model.config.frame_samples
        sess = DuplexSession(model, system_prompt=args.system_prompt, reference=ref, config=cfg)
        f0 = sess.start()
        out_audio = [f0.audio]
        text_parts = [f0.text]
        step_ms = []
        for i in range(n_frames):
            chunk = user_wav[i * model.config.frame_samples : (i + 1) * model.config.frame_samples]
            fr = sess.step(chunk)
            out_audio.append(fr.audio)
            text_parts.append(fr.text)
            step_ms.append(fr.seconds * 1e3)
            if fr.done:
                break

    full_audio = np.concatenate(out_audio)
    transcript = "".join(text_parts).strip()
    if args.out_wav:
        Path(args.out_wav).parent.mkdir(parents=True, exist_ok=True)
        save_wav(args.out_wav, full_audio, SAMPLE_RATE)

    s = sorted(step_ms) if step_ms else [0.0]
    summary = {
        "mode": "offline",
        "backend": args.backend,
        "frames": len(out_audio),
        "audio_seconds": round(len(full_audio) / SAMPLE_RATE, 2),
        "step_p50_ms": round(statistics.median(s), 2),
        "step_p90_ms": round(s[int(0.9 * (len(s) - 1))], 2),
        "transcript": transcript,
        "out_wav": args.out_wav or None,
    }
    print(json.dumps(summary, indent=2))


async def _ws_one_client(
    client_idx: int,
    base_url: str,
    user_wav: np.ndarray,
    system_prompt: str,
    ref_b64: str | None,
    speak_first: bool,
    temperature: float,
    guidance_scale: float,
    realtime_pace: bool,
) -> dict:
    payload: dict = {
        "system_prompt": system_prompt,
        "speak_first": speak_first,
        "temperature": temperature,
        "guidance_scale": guidance_scale,
    }
    if ref_b64:
        payload["reference_wav_b64"] = ref_b64

    async with aiohttp.ClientSession() as http:
        async with http.post(f"{base_url}/api/session", json=payload) as r:
            r.raise_for_status()
            sid = (await r.json())["session_id"]

        ws_url = base_url.replace("http://", "ws://").replace("https://", "wss://") + f"/api/ws?session_id={sid}"
        out_audio: list[np.ndarray] = []
        text_parts: list[str] = []
        rtt_ms: list[float] = []
        server_step_ms: list[float] = []

        async with http.ws_connect(ws_url, max_msg_size=4 * 1024 * 1024) as ws:
            # Wait for handshake + frame 0 (audio + text)
            msg = await ws.receive_bytes()
            kind, data = decode_ws_msg(msg)
            assert kind == KIND_HANDSHAKE, f"expected handshake, got {kind}"
            hs = json.loads(data.decode("utf-8"))
            frame_samples = int(hs["frame_samples"])
            frame_period_s = frame_samples / float(hs["sample_rate"])

            # Receive frame 0
            for _ in range(2):
                k, d = decode_ws_msg(await ws.receive_bytes())
                if k == KIND_AUDIO:
                    out_audio.append(pcm16_to_float32(d))
                elif k == KIND_TEXT:
                    meta = json.loads(d.decode("utf-8"))
                    text_parts.append(meta["text"])

            n_frames = len(user_wav) // frame_samples
            for i in range(n_frames):
                chunk = user_wav[i * frame_samples : (i + 1) * frame_samples]
                t0 = time.perf_counter()
                await ws.send_bytes(encode_ws_msg(KIND_AUDIO, float32_to_pcm16(chunk)))

                got_audio = got_text = False
                while not (got_audio and got_text):
                    m = await ws.receive()
                    if m.type != aiohttp.WSMsgType.BINARY:
                        break
                    k, d = decode_ws_msg(m.data)
                    if k == KIND_AUDIO:
                        out_audio.append(pcm16_to_float32(d))
                        got_audio = True
                    elif k == KIND_TEXT:
                        meta = json.loads(d.decode("utf-8"))
                        text_parts.append(meta["text"])
                        server_step_ms.append(float(meta["step_ms"]))
                        got_text = True
                    elif k == KIND_CONTROL:
                        break
                dt = time.perf_counter() - t0
                rtt_ms.append(dt * 1e3)
                if realtime_pace and dt < frame_period_s:
                    await asyncio.sleep(frame_period_s - dt)

            await ws.send_bytes(encode_ws_msg(KIND_CONTROL, json.dumps({"type": "stop"}).encode()))

    s_rtt = sorted(rtt_ms) if rtt_ms else [0.0]
    s_srv = sorted(server_step_ms) if server_step_ms else [0.0]
    return {
        "client": client_idx,
        "frames": len(out_audio),
        "rtt_p50_ms": round(statistics.median(s_rtt), 2),
        "rtt_p90_ms": round(s_rtt[int(0.9 * (len(s_rtt) - 1))], 2),
        "server_step_p50_ms": round(statistics.median(s_srv), 2),
        "transcript": "".join(text_parts).strip(),
        "audio": np.concatenate(out_audio) if out_audio else np.zeros(0, dtype=np.float32),
    }


async def run_ws(args: argparse.Namespace) -> None:
    user_wav = _load_or_synth_user_audio(args.user_wav, args.frames, 3200)
    ref_b64 = base64.b64encode(Path(args.reference_wav).read_bytes()).decode("ascii") if args.reference_wav else None
    t0 = time.perf_counter()
    results = await asyncio.gather(
        *[
            _ws_one_client(
                i,
                args.server_url.rstrip("/"),
                user_wav,
                args.system_prompt,
                ref_b64,
                args.speak_first,
                args.temperature,
                args.guidance_scale,
                args.realtime,
            )
            for i in range(args.concurrency)
        ]
    )
    wall_s = time.perf_counter() - t0
    if args.out_wav and results:
        Path(args.out_wav).parent.mkdir(parents=True, exist_ok=True)
        save_wav(args.out_wav, results[0]["audio"], SAMPLE_RATE)

    summary = {
        "mode": "ws",
        "concurrency": args.concurrency,
        "wall_s": round(wall_s, 2),
        "clients": [{k: v for k, v in r.items() if k != "audio"} for r in results],
    }
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Haru-4B Full-Duplex CLI Client & Offline Wav-to-Wav Harness")
    ap.add_argument("--mode", choices=["offline", "ws"], default="offline")
    ap.add_argument("--checkpoint", default="/home/ec2-user/.cache/haru-4b")
    ap.add_argument("--backend", choices=["neuron", "cpu"], default="neuron")
    ap.add_argument("--server-url", default="http://127.0.0.1:8998")
    ap.add_argument("--user-wav", default="")
    ap.add_argument("--reference-wav", default="")
    ap.add_argument("--out-wav", default="")
    ap.add_argument("--system-prompt", default="You are Haru, a helpful conversational voice assistant.")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--speak-first", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--guidance-scale", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--realtime", action="store_true")
    args = ap.parse_args()

    if args.mode == "offline":
        run_offline(args)
    else:
        asyncio.run(run_ws(args))


if __name__ == "__main__":
    main()
