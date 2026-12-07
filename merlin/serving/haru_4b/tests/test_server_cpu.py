"""Tier-1 CPU tests for Haru-4B full-duplex WebSocket server and protocol."""

from __future__ import annotations

import asyncio
import json

import aiohttp
from aiohttp.test_utils import TestClient, TestServer
import numpy as np

from merlin.serving.haru_4b.audio import float32_to_pcm16, pcm16_to_float32
from merlin.serving.haru_4b.config import HaruConfig
from merlin.serving.haru_4b.model import HaruModel
from merlin.serving.haru_4b.server import (
    KIND_AUDIO,
    KIND_CONTROL,
    KIND_HANDSHAKE,
    KIND_TEXT,
    HaruDuplexServer,
    _CPUBackendAdapter,
    decode_ws_msg,
    encode_ws_msg,
)


async def _run_server_concurrency_test() -> None:
    cfg = HaruConfig.tiny()
    model = HaruModel(cfg).eval()
    import torch

    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.02)
    adapter = _CPUBackendAdapter(model, max_sessions=2)
    srv = HaruDuplexServer(adapter, batch_wait_ms=2.0)

    async with TestServer(srv.build_app()) as test_srv:
        async with TestClient(test_srv) as client:
            # 1. Health check
            resp = await client.get("/health")
            assert resp.status == 200
            h = await resp.json()
            assert h["status"] == "ok"
            assert h["batch_size"] == 2
            assert h["frame_samples"] == cfg.frame_samples

            # 2. Index UI check
            idx = await client.get("/")
            assert idx.status == 200
            assert "Haru-4B" in await idx.text()

            # 3. Two simultaneous full-duplex WebSocket calls
            async def run_call(call_i: int) -> int:
                r = await client.post(
                    "/api/session",
                    json={"system_prompt": "", "speak_first": True, "temperature": 0.0, "seed": call_i},
                )
                assert r.status == 200
                sid = (await r.json())["session_id"]
                received_frames = 0
                async with client.ws_connect(f"/api/ws?session_id={sid}") as ws:
                    k, d = decode_ws_msg(await ws.receive_bytes())
                    assert k == KIND_HANDSHAKE
                    hs = json.loads(d.decode("utf-8"))
                    fs = hs["frame_samples"]

                    # Frame 0 (audio + text)
                    k1, d1 = decode_ws_msg(await ws.receive_bytes())
                    k2, d2 = decode_ws_msg(await ws.receive_bytes())
                    assert {k1, k2} == {KIND_AUDIO, KIND_TEXT}
                    aud0 = pcm16_to_float32(d1 if k1 == KIND_AUDIO else d2)
                    assert aud0.shape == (fs,)
                    received_frames += 1

                    # Send 3 user PCM frames and receive 3 model frames
                    for _ in range(3):
                        user_pcm = np.zeros(fs, dtype=np.float32)
                        await ws.send_bytes(encode_ws_msg(KIND_AUDIO, float32_to_pcm16(user_pcm)))
                        ka, da = decode_ws_msg(await ws.receive_bytes())
                        kt, dt = decode_ws_msg(await ws.receive_bytes())
                        assert {ka, kt} == {KIND_AUDIO, KIND_TEXT}
                        aud = pcm16_to_float32(da if ka == KIND_AUDIO else dt)
                        assert aud.shape == (fs,)
                        received_frames += 1

                    await ws.send_bytes(encode_ws_msg(KIND_CONTROL, json.dumps({"type": "stop"}).encode()))
                return received_frames

            counts = await asyncio.gather(run_call(0), run_call(1))
            assert counts == [4, 4]


def test_websocket_full_duplex_concurrent():
    asyncio.run(_run_server_concurrency_test())
