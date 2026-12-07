"""OpenPI / RoboLab websocket policy server for the Trainium engine (BFL ``serve-robolab`` protocol).

On connection the server sends its packed metadata; each client frame is one packed observation
(``observation/image`` uint8 (540, 640, 3) composite, or the three DROID views; ``observation/joint_position``
(7,); ``observation/gripper_position``; ``prompt``), answered with ``{"action": float32 (32, 8),
"server_timing": {...}}``. ``server_timing`` carries BFL's ``infer_ms`` plus ``queue_ms`` (time the request
waited for the engine behind other clients' requests) and the per-stage split. Requests from all
connections are served one at a time in arrival order (one engine per NeuronCore). An optional
``seed`` key pins the noise seed (BFL: ``seed_base + query count``).

usage (inside docker/run.sh): python -I bench/serve.py --port 8000 [--warmup 2]
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import os
import threading
import time
import traceback
from pathlib import Path

import msgpack
import numpy as np


def pack_array(obj):
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array)

VIEW_KEYS = ("observation/wrist_image_left", "observation/exterior_image_1_left",
             "observation/exterior_image_2_left")


def compose_views(wrist: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """RoBoArena views -> the 540x640 composite (bilinear half-size exteriors, truncated to uint8)."""
    import torch
    import torch.nn.functional as F

    def half(img):
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float()
        r = F.interpolate(t, size=(img.shape[0] // 2, img.shape[1] // 2), mode="bilinear", align_corners=False)
        return r[0].permute(1, 2, 0).numpy().astype(np.uint8)

    return np.concatenate([wrist, np.concatenate([half(left), half(right)], axis=1)], axis=0)


def observation(obs: dict) -> tuple[np.ndarray, np.ndarray, str]:
    if "observation/image" in obs:
        image = np.asarray(obs["observation/image"])
    else:
        image = compose_views(*(np.asarray(obs[k]) for k in VIEW_KEYS))
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    joints = np.asarray(obs["observation/joint_position"], dtype=np.float32)
    joints = joints[-1] if joints.ndim == 2 else joints
    gripper = np.asarray(obs["observation/gripper_position"], dtype=np.float32).reshape(-1)[-1:]
    state = np.concatenate([joints.reshape(-1), gripper])
    assert image.shape == (540, 640, 3) and state.shape == (8,) and np.isfinite(state).all()
    return image, state, str(obs.get("prompt", "") or "")


class Server:
    def __init__(self, engine, seed_base: int = 0):
        self.engine, self.seed_base, self.queries = engine, seed_base, 0
        self.lock = threading.Lock()  # one request on the engine at a time, FIFO by arrival

    def infer(self, obs: dict, arrived: float) -> dict:
        with self.lock:
            started = time.monotonic()
            self.queries += 1
            seed = int(obs["seed"]) if "seed" in obs else self.seed_base + self.queries
            image, state, prompt = observation(obs)
            actions, tm = self.engine.infer(image, state, prompt, seed)
            done = time.monotonic()
        return {"action": actions,
                "server_timing": {"infer_ms": (done - started) * 1e3, "queue_ms": (started - arrived) * 1e3,
                                  "stages_ms": tm.stages_ms, "text_cache_hit": tm.text_cache_hit,
                                  "seed": seed}}

    async def handle(self, websocket):
        import websockets

        await websocket.send(packb({"engine": "flux3-trn2-nki", "chunk": 32, "action_dim": 8, "fps": 15}))
        while True:
            try:
                raw = await websocket.recv()
                arrived = time.monotonic()
                obs = unpackb(raw)
                response = await asyncio.to_thread(self.infer, obs, arrived)
                await websocket.send(packb(response))
            except websockets.ConnectionClosed:
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(code=1011, reason="Internal server error. Traceback in previous frame.")
                raise

    async def serve(self, host: str, port: int):
        import websockets.asyncio.server

        async with websockets.asyncio.server.serve(self.handle, host, port, compression=None, max_size=None) as s:
            print(f"server: ready on {host}:{port}", flush=True)
            await s.serve_forever()


def resolve_weight_paths(weights_dir: str | None = None, *, dit_path: str = "", vae_path: str = "",
                         text_dir: str = "") -> tuple[str, str, str]:
    base = Path(weights_dir or os.environ.get("FLUX3_WEIGHTS", "/weights"))
    return (
        dit_path or str(base / "flux-3-action-droid" / "model.safetensors"),
        vae_path or str(base / "flux-3-action-base" / "video_vae.safetensors"),
        text_dir or str(base / "flux-3-action-base" / "text_encoder"),
    )


def preencode_prompts(engine, prompts_path: str) -> int:
    """Pre-encode non-empty captions (one per line) into ``engine.text`` cache."""
    if not prompts_path:
        return 0
    count = 0
    for line in Path(prompts_path).read_text(encoding="utf-8").splitlines():
        caption = line.strip()
        if caption:
            engine.text.get(caption)
            count += 1
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--text-threads", type=int, default=4)
    ap.add_argument("--tp", type=int, default=int(os.environ.get("FLUX3_TP", "1")),
                    help="tensor-parallel DiT over logical cores 0..tp-1 (NEURON_RT_VISIBLE_CORES must cover them)")
    ap.add_argument("--weights-dir", default="", help="root weights dir (default: $FLUX3_WEIGHTS or /weights)")
    ap.add_argument("--dit-path", default="", help="override DiT safetensors path")
    ap.add_argument("--vae-path", default="", help="override video VAE safetensors path")
    ap.add_argument("--text-dir", default="", help="override Qwen3-VL text encoder dir")
    ap.add_argument("--prompts", default="", help="file of captions to pre-encode (one per line)")
    a = ap.parse_args()
    from .engine import Engine

    dit_path, vae_path, text_dir = resolve_weight_paths(
        a.weights_dir, dit_path=a.dit_path, vae_path=a.vae_path, text_dir=a.text_dir,
    )
    eng = Engine(dit_path=dit_path, vae_path=vae_path, text_dir=text_dir,
                 text_threads=a.text_threads, tp=a.tp,
                 log=lambda s: print(s, flush=True))
    try:
        t0 = time.perf_counter()
        eng.warmup(n=a.warmup)
        n_prompts = preencode_prompts(eng, a.prompts)
        if n_prompts:
            print(f"server: pre-encoded {n_prompts} prompt(s) from {a.prompts}", flush=True)
        print(f"server: warm-up ({a.warmup} requests incl. compile) {time.perf_counter() - t0:.0f} s", flush=True)
        asyncio.run(Server(eng).serve(a.host, a.port))
    finally:
        eng.close()


if __name__ == "__main__":
    main()
