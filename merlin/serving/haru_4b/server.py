"""Full-duplex WebSocket & HTTP server for Haru-4B on AWS Trainium2 (or CPU).

Endpoints:
  - ``GET  /``               Browser full-duplex demo UI (microphone -> 24 kHz PCM16 -> speaker)
  - ``GET  /health``         Engine status, active sessions, capacity, and HBM stats
  - ``POST /api/session``    Create/configure a session (system_prompt, optional WAV reference, sampling)
  - ``GET  /api/ws``         Full-duplex WebSocket (``?session_id=...``):
       * ``0x00`` + JSON     Server handshake (sent once prompt is prefilled, includes frame_samples & sample_rate)
       * ``0x01`` + PCM16    Bidirectional 24 kHz mono 16-bit PCM frame (3200 samples = 6400 bytes)
       * ``0x02`` + JSON     Server text & telemetry delta (``token``, ``text``, ``index``, ``step_ms``)
       * ``0x03`` + JSON     Control / done / error message

Supports single-core Neuron, batched Neuron (continuous multi-session stepping), and CPU/tiny
backends for Tier-1 testing without Trainium hardware.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from aiohttp import WSMsgType, web

from .audio import SAMPLE_RATE, decode_wav_bytes, float32_to_pcm16, pcm16_to_float32, prepare_reference
from .config import HaruConfig
from .model import HaruModel, load_haru_cpu
from .session import DuplexConfig, DuplexSession, Frame

logger = logging.getLogger("haru_4b.server")

KIND_HANDSHAKE = 0x00
KIND_AUDIO = 0x01
KIND_TEXT = 0x02
KIND_CONTROL = 0x03

STATIC_DIR = Path(__file__).resolve().parent / "static"


def encode_ws_msg(kind: int, payload: bytes) -> bytes:
    return bytes([kind]) + payload


def decode_ws_msg(data: bytes) -> tuple[int, bytes]:
    if not data:
        return -1, b""
    return data[0], data[1:]


@dataclass
class PendingSession:
    session_id: str
    system_prompt: str
    reference: np.ndarray | None
    config: DuplexConfig
    created_at: float


class _CPUBackendAdapter:
    """Thread-safe adapter wrapping CPU ``HaruModel`` behind the same interface as ``HaruNeuronEngine``."""

    def __init__(self, model: HaruModel, max_sessions: int = 4):
        self.model = model
        self.cfg = model.config
        self.batch_size = max_sessions
        self.max_seq = 4096
        self._sessions: list[DuplexSession | None] = [None] * max_sessions
        self._reserved: list[bool] = [False] * max_sessions

    def warmup(self) -> float:
        return 0.0

    def active_count(self) -> int:
        return sum(self._reserved)

    def allocate_slot(self) -> int | None:
        for i, used in enumerate(self._reserved):
            if not used:
                self._reserved[i] = True
                return i
        return None

    def release_slot(self, slot: int) -> None:
        self._sessions[slot] = None
        self._reserved[slot] = False

    def start_session(
        self,
        slot: int,
        session_id: str,
        system_prompt: str = "",
        reference: np.ndarray | None = None,
        config: DuplexConfig | None = None,
    ) -> Frame:
        sess = DuplexSession(self.model, system_prompt=system_prompt, reference=reference, config=config)
        self._sessions[slot] = sess
        return sess.start()

    def step_batch(self, user_audio_by_slot: dict[int, np.ndarray]) -> dict[int, Frame]:
        out: dict[int, Frame] = {}
        for slot, pcm in user_audio_by_slot.items():
            sess = self._sessions[slot]
            if sess is not None:
                out[slot] = sess.step(pcm)
        return out

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "cpu",
            "batch_size": self.batch_size,
            "max_seq": self.max_seq,
            "active_sessions": self.active_count(),
            "hbm_gib": {},
        }


class HaruDuplexServer:
    """Async aiohttp full-duplex server with a batched step-loop scheduler."""

    def __init__(self, engine: Any, batch_wait_ms: float = 10.0):
        self.engine = engine
        self.cfg: HaruConfig = engine.cfg
        self.batch_wait_s = batch_wait_ms / 1000.0
        self.pending: dict[str, PendingSession] = {}
        self._engine_lock = asyncio.Lock()
        self._step_queue: dict[int, tuple[np.ndarray, asyncio.Future[Frame]]] = {}
        self._step_event = asyncio.Event()
        self._worker_task: asyncio.Task[None] | None = None

    def build_app(self) -> web.Application:
        app = web.Application(client_max_size=32 * 1024 * 1024)
        app.on_startup.append(self._on_startup)
        app.on_cleanup.append(self._on_cleanup)
        app.router.add_get("/", self.handle_index)
        app.router.add_get("/health", self.handle_health)
        app.router.add_post("/api/session", self.handle_create_session)
        app.router.add_get("/api/ws", self.handle_ws)
        return app

    async def _on_startup(self, app: web.Application) -> None:
        self._worker_task = asyncio.create_task(self._step_loop())

    async def _on_cleanup(self, app: web.Application) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass

    async def _step_loop(self) -> None:
        """Coalesces arriving user audio frames across concurrent sessions into one batched engine step."""
        loop = asyncio.get_running_loop()
        while True:
            await self._step_event.wait()
            if self.engine.active_count() > 1 and self.batch_wait_s > 0:
                await asyncio.sleep(self.batch_wait_s)
            self._step_event.clear()
            if not self._step_queue:
                continue
            batch_items = dict(self._step_queue)
            self._step_queue.clear()
            audio_map = {slot: pcm for slot, (pcm, _) in batch_items.items()}
            try:
                async with self._engine_lock:
                    frames = await loop.run_in_executor(None, self.engine.step_batch, audio_map)
                for slot, (_, fut) in batch_items.items():
                    if not fut.done():
                        if slot in frames:
                            fut.set_result(frames[slot])
                        else:
                            fut.set_exception(RuntimeError(f"slot {slot} released during step"))
            except Exception as exc:
                for _, fut in batch_items.values():
                    if not fut.done():
                        fut.set_exception(exc)

    async def handle_index(self, request: web.Request) -> web.Response:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            return web.Response(text="Haru-4B Trainium2 Server (index.html missing)", content_type="text/plain")
        return web.Response(text=index_path.read_text(encoding="utf-8"), content_type="text/html")

    async def handle_health(self, request: web.Request) -> web.Response:
        info = self.engine.stats()
        info.update(
            {
                "status": "ok",
                "sample_rate": self.cfg.sample_rate,
                "frame_samples": self.cfg.frame_samples,
                "frame_rate": self.cfg.frame_rate,
                "frame_budget_ms": round(1000.0 / self.cfg.frame_rate, 2),
            }
        )
        return web.json_response(info)

    async def handle_create_session(self, request: web.Request) -> web.Response:
        body = await request.json() if request.can_read_body else {}
        system_prompt = str(body.get("system_prompt", ""))[:4000]
        speak_first = bool(body.get("speak_first", False))
        temperature = float(body.get("temperature", 0.7))
        top_k = int(body.get("top_k", 25))
        guidance_scale = float(body.get("guidance_scale", 1.5))
        max_frames = int(body.get("max_frames", self.engine.max_seq - 1))
        seed = body.get("seed", None)
        if seed is not None:
            seed = int(seed)

        ref_audio = None
        if body.get("reference_wav_b64"):
            raw = base64.b64decode(body["reference_wav_b64"])
            ref_audio = prepare_reference(decode_wav_bytes(raw, sample_rate=self.cfg.sample_rate))

        sid = uuid.uuid4().hex[:12]
        self.pending[sid] = PendingSession(
            session_id=sid,
            system_prompt=system_prompt,
            reference=ref_audio,
            config=DuplexConfig(
                guidance_scale=guidance_scale,
                temperature=temperature,
                top_k=top_k,
                speak_first=speak_first,
                max_frames=max_frames,
                seed=seed,
            ),
            created_at=time.time(),
        )
        # Keep bounded pending map
        while len(self.pending) > 128:
            oldest = next(iter(self.pending))
            self.pending.pop(oldest, None)
        return web.json_response({"session_id": sid})

    async def handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(max_msg_size=4 * 1024 * 1024)
        await ws.prepare(request)

        sid = request.query.get("session_id", "")
        spec = self.pending.pop(sid, None)
        if spec is None:
            spec = PendingSession(
                session_id=sid or uuid.uuid4().hex[:12],
                system_prompt=request.query.get("system_prompt", ""),
                reference=None,
                config=DuplexConfig(
                    speak_first=request.query.get("speak_first", "0") in ("1", "true", "True"),
                    temperature=float(request.query.get("temperature", "0.7")),
                    guidance_scale=float(request.query.get("guidance_scale", "1.5")),
                ),
                created_at=time.time(),
            )

        async with self._engine_lock:
            slot = self.engine.allocate_slot()
        if slot is None:
            await ws.send_bytes(
                encode_ws_msg(KIND_CONTROL, json.dumps({"type": "error", "error": "server at max concurrency"}).encode())
            )
            await ws.close(code=1013, message=b"server busy")
            return ws

        loop = asyncio.get_running_loop()
        frame_samples = self.cfg.frame_samples
        pcm_buf = np.zeros(0, dtype=np.float32)

        try:
            async with self._engine_lock:
                frame0: Frame = await loop.run_in_executor(
                    None,
                    self.engine.start_session,
                    slot,
                    spec.session_id,
                    spec.system_prompt,
                    spec.reference,
                    spec.config,
                )

            handshake = {
                "session_id": spec.session_id,
                "slot": slot,
                "sample_rate": self.cfg.sample_rate,
                "frame_samples": frame_samples,
                "frame_rate": self.cfg.frame_rate,
            }
            await ws.send_bytes(encode_ws_msg(KIND_HANDSHAKE, json.dumps(handshake).encode()))
            await self._send_frame(ws, frame0)

            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    kind, payload = decode_ws_msg(msg.data)
                    if kind == KIND_AUDIO:
                        samples = pcm16_to_float32(payload)
                        pcm_buf = np.concatenate([pcm_buf, samples])
                        while pcm_buf.shape[0] >= frame_samples:
                            user_frame = pcm_buf[:frame_samples]
                            pcm_buf = pcm_buf[frame_samples:]
                            fut: asyncio.Future[Frame] = loop.create_future()
                            self._step_queue[slot] = (user_frame, fut)
                            self._step_event.set()
                            frame = await fut
                            await self._send_frame(ws, frame)
                            if frame.done:
                                await ws.send_bytes(
                                    encode_ws_msg(KIND_CONTROL, json.dumps({"type": "done"}).encode())
                                )
                                await ws.close()
                                return ws
                    elif kind == KIND_CONTROL:
                        ctrl = json.loads(payload.decode("utf-8"))
                        if ctrl.get("type") == "stop":
                            break
                elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                    break
        except Exception as exc:
            logger.exception("WebSocket error on slot %d", slot)
            if not ws.closed:
                await ws.send_bytes(
                    encode_ws_msg(KIND_CONTROL, json.dumps({"type": "error", "error": str(exc)}).encode())
                )
        finally:
            self._step_queue.pop(slot, None)
            async with self._engine_lock:
                self.engine.release_slot(slot)
        return ws

    async def _send_frame(self, ws: web.WebSocketResponse, frame: Frame) -> None:
        await ws.send_bytes(encode_ws_msg(KIND_AUDIO, float32_to_pcm16(frame.audio)))
        meta = {
            "token": frame.token,
            "text": frame.text,
            "index": frame.index,
            "step_ms": round(frame.seconds * 1e3, 2),
            "done": frame.done,
        }
        await ws.send_bytes(encode_ws_msg(KIND_TEXT, json.dumps(meta).encode("utf-8")))


def create_engine(args: argparse.Namespace):
    if args.backend == "tiny":
        cfg = HaruConfig.tiny()
        model = HaruModel(cfg).eval()
        return _CPUBackendAdapter(model, max_sessions=args.batch_size)
    if args.backend == "cpu":
        model = load_haru_cpu(args.checkpoint)
        return _CPUBackendAdapter(model, max_sessions=args.batch_size)
    if args.dp > 1:
        from .neuron.dp_pool import HaruDPPool

        pool = HaruDPPool(
            args.checkpoint,
            num_replicas=args.dp,
            batch_per_replica=args.batch_size,
            max_seq=args.max_seq,
            codec_microbatch=args.codec_microbatch,
        )
        warm_s = pool.warmup()
        logger.info(
            "Neuron DP=%d pool warmed up in %.2fs (per_replica_B=%d, total_C=%d, max_seq=%d)",
            args.dp,
            warm_s,
            args.batch_size,
            pool.batch_size,
            args.max_seq,
        )
        return pool
    from .neuron.engine import HaruNeuronEngine

    eng = HaruNeuronEngine(
        args.checkpoint,
        batch_size=args.batch_size,
        max_seq=args.max_seq,
        codec_microbatch=args.codec_microbatch,
        device_index=args.device_index,
        compile_graphs=True,
    )
    warm_s = eng.warmup()
    logger.info("Neuron engine warmed up in %.2fs (B=%d, max_seq=%d)", warm_s, args.batch_size, args.max_seq)
    return eng


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Haru-4B Full-Duplex Speech-to-Speech Server (Trainium2 / CPU)")
    ap.add_argument("--checkpoint", default="/home/ec2-user/.cache/haru-4b")
    ap.add_argument("--backend", choices=["neuron", "cpu", "tiny"], default="neuron")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8998)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--dp", type=int, default=1, help="Number of data-parallel NeuronCore replicas (1..4 on trn2.3xlarge)")
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--codec-microbatch", type=int, default=8)
    ap.add_argument("--device-index", type=int, default=0)
    ap.add_argument("--batch-wait-ms", type=float, default=8.0)
    args = ap.parse_args()

    engine = create_engine(args)
    server = HaruDuplexServer(engine, batch_wait_ms=args.batch_wait_ms)
    web.run_app(server.build_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
