"""Serving benchmark for a FLUX 3 Action DROID policy server (OpenPI / RoboLab websocket protocol).

Three layers, as VLA serving is benchmarked (SGLang / OpenPI microbenchmarks, RTC-style real-time
control, multi-robot fleet serving):

  seq    sequential microbenchmark: one request in flight, warm-up, then N requests over real DROID
         observations; client round-trip and server time (and its stage split) as p50 / p90 / p99;
         plus cold-prompt requests (first request of an instruction pays for the text encoder).
  loop   one robot in closed loop at 15 Hz replaying a real DROID episode, in two execution modes:
           sync   BFL's default ``select_action``: execute the 32-action chunk, then the robot holds
                  still while the next chunk is inferred;
           async  LeRobot-async style without inpainting (the released DROID checkpoint has
                  ``rtc_max_prefix = 0``): request the next chunk when ``trigger`` actions are left; on
                  arrival drop the actions whose tick has passed; a tick with an empty queue is a stall.
  fleet  N robots (async mode, random phase, each its own episode) against the servers in --servers,
         robot i on server i mod M; sweeps N.

The world in a replay advances with the robot: the observation sent is the episode frame at the number
of actions executed so far, so a stalled robot sees the same frame.

usage:
  python -I bench.py seq   --servers ws://127.0.0.1:8000 --traces DIR [--n 60] [--warmup 10]
  python -I bench.py loop  --servers ... --traces DIR --mode async|sync --seconds 120 [--trigger K]
  python -I bench.py fleet --servers ws://..:8000,ws://..:8001 --traces DIR --robots 1,2,4 --seconds 120
  --fake-latency-ms X  replaces the servers by an in-process stub answering after X ms (to put published
                       GPU latencies through the identical closed-loop harness; FIFO per stub server)
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import glob
import json
import math
import os
import random
import time

import msgpack
import numpy as np

TICK = 1.0 / 15.0
EPISODE_LIMIT = None
CHUNK = 32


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


def pct(xs, q):
    return float(np.percentile(np.asarray(xs, dtype=np.float64), q)) if len(xs) else float("nan")


def summary(xs):
    return {"n": len(xs), "mean": float(np.mean(xs)) if xs else float("nan"),
            "p50": pct(xs, 50), "p90": pct(xs, 90), "p99": pct(xs, 99), "max": float(max(xs)) if xs else float("nan")}


class Episode:
    def __init__(self, path: str):
        d = np.load(path)
        self.composite, self.state, self.action = d["composite"], d["state"], d["action"]
        meta = json.load(open(path[:-4] + ".json"))
        self.caption, self.index, self.n = meta["caption"], meta["episode_index"], len(self.state)
        self.captions = [c.strip() for c in meta["captions"].split(" | ")]

    def obs(self, f: int, prompt: str | None = None, seed: int | None = None) -> dict:
        f %= self.n
        o = {"observation/image": self.composite[f], "observation/joint_position": self.state[f, :7],
             "observation/gripper_position": self.state[f, 7:], "prompt": prompt or self.caption}
        if seed is not None:
            o["seed"] = seed
        return o


def load_episodes(traces: str, limit: int | None = None) -> list[Episode]:
    limit = limit or EPISODE_LIMIT
    paths = sorted(glob.glob(os.path.join(traces, "ep_*.npz")))[:limit]
    assert paths, f"no traces in {traces}"
    return [Episode(p) for p in paths]


# ------------------------------------------------------------------------------- transport
class Client:
    """One websocket connection (one robot)."""

    def __init__(self, uri: str):
        self.uri = uri

    async def __aenter__(self):
        import websockets.asyncio.client

        self.ws = await websockets.asyncio.client.connect(self.uri, max_size=None, compression=None,
                                                          ping_interval=None)
        self.metadata = unpackb(await self.ws.recv())
        return self

    async def __aexit__(self, *exc):
        await self.ws.close()

    async def infer(self, obs: dict) -> tuple[dict, float]:
        t = time.monotonic()
        await self.ws.send(packb(obs))
        raw = await self.ws.recv()
        if isinstance(raw, str):
            raise RuntimeError(raw)
        return unpackb(raw), (time.monotonic() - t) * 1e3


class FakeServer:
    """In-process stand-in: FIFO, fixed service time (a published latency), zero actions."""

    def __init__(self, latency_ms: float):
        self.latency, self.lock = latency_ms / 1e3, asyncio.Lock()


class FakeClient:
    def __init__(self, server: FakeServer):
        self.server = server

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def infer(self, obs: dict) -> tuple[dict, float]:
        t = time.monotonic()
        async with self.server.lock:
            started = time.monotonic()
            await asyncio.sleep(self.server.latency)
        resp = {"action": np.zeros((CHUNK, 8), np.float32),
                "server_timing": {"infer_ms": self.server.latency * 1e3, "queue_ms": (started - t) * 1e3}}
        return resp, (time.monotonic() - t) * 1e3


def make_clients(args, n: int):
    if args.fake_latency_ms:
        servers = [FakeServer(args.fake_latency_ms) for _ in range(args.fake_servers)]
        return [FakeClient(servers[i % len(servers)]) for i in range(n)]
    uris = args.servers.split(",")
    return [Client(uris[i % len(uris)]) for i in range(n)]


# ------------------------------------------------------------------------------- layer 1
async def run_seq(args):
    eps = load_episodes(args.traces)
    rng = random.Random(0)
    (client,) = make_clients(args, 1)
    out = {"client_ms": [], "infer_ms": [], "stages": {}, "cold": []}
    async with client:
        for i in range(args.warmup + args.n):
            ep = eps[i % len(eps)]
            resp, rtt = await client.infer(ep.obs(rng.randrange(ep.n), seed=i))
            st = resp["server_timing"]
            if i < args.warmup:
                continue
            out["client_ms"].append(rtt)
            out["infer_ms"].append(st["infer_ms"])
            for k, v in (st.get("stages_ms") or {}).items():
                out["stages"].setdefault(k, []).append(v)
        # cold prompts: alternative phrasings never sent before
        cold = [(ep, c) for ep in eps for c in ep.captions[1:]][: args.cold]
        for j, (ep, cap) in enumerate(cold):
            resp, rtt = await client.infer(ep.obs(0, prompt=cap + " ", seed=10_000 + j))
            st = resp["server_timing"]
            out["cold"].append({"client_ms": rtt, "infer_ms": st["infer_ms"], "hit": st.get("text_cache_hit"),
                                "text_ms": (st.get("stages_ms") or {}).get("text")})
    res = {"layer": "seq", "n": args.n, "warmup": args.warmup, "client_ms": summary(out["client_ms"]),
           "server_ms": summary(out["infer_ms"]),
           "stages_ms": {k: summary(v) for k, v in out["stages"].items()},
           "cold_prompt": {"client_ms": summary([c["client_ms"] for c in out["cold"]]),
                           "text_ms": summary([c["text_ms"] for c in out["cold"] if c["text_ms"] is not None]),
                           "all_misses": all(c["hit"] is False for c in out["cold"])} if out["cold"] else None}
    return res


# ------------------------------------------------------------------------------- layers 2 and 3
class Robot:
    def __init__(self, rid: int, client, ep: Episode, mode: str, trigger: int, seconds: float, phase: float):
        self.rid, self.client, self.ep, self.mode, self.trigger = rid, client, ep, mode, trigger
        self.seconds, self.phase = seconds, phase
        self.queue: list[int] = []         # (just counts; the action values do not move the replay)
        self.executed = 0
        self.stall_ticks = 0
        self.stall_events = 0
        self.ticks = 0
        self.requests: list[dict] = []
        self.inflight: asyncio.Task | None = None
        self.sent_tick = 0
        self.seed = rid * 1_000_000

    async def _request(self, tick: int):
        self.seed += 1
        obs = self.ep.obs(self.executed, seed=self.seed)
        resp, rtt = await self.client.infer(obs)
        return tick, resp, rtt

    async def run(self, t0: float):
        await asyncio.sleep(self.phase)
        start = time.monotonic()
        stalled_prev = False
        tick = 0
        while True:
            now = time.monotonic()
            if now - start >= self.seconds:
                break
            # deliver a finished request at this tick
            if self.inflight is not None and self.inflight.done():
                sent, resp, rtt = self.inflight.result()
                self.inflight = None
                d = tick - sent
                st = resp["server_timing"]
                rec = {"rtt_ms": rtt, "infer_ms": st["infer_ms"], "queue_ms": st.get("queue_ms", 0.0),
                       "delay_ticks": d, "queue_left_at_arrival": len(self.queue)}
                if self.mode == "sync":
                    self.queue = list(range(CHUNK))
                    rec["on_time"] = None
                else:
                    rec["on_time"] = len(self.queue) > 0
                    fresh = CHUNK - d
                    rec["stale_chunk"] = fresh <= 0
                    self.queue = list(range(max(fresh, 0))) if fresh > 0 else self.queue
                self.requests.append(rec)
            # request
            if self.inflight is None:
                if (self.mode == "sync" and not self.queue) or (self.mode == "async" and len(self.queue) <= self.trigger):
                    self.inflight = asyncio.ensure_future(self._request(tick))
            # execute one action per tick
            if self.queue:
                self.queue.pop(0)
                self.executed += 1
                stalled_prev = False
            else:
                self.stall_ticks += 1
                if not stalled_prev and tick > 0:
                    self.stall_events += 1
                stalled_prev = True
            self.ticks += 1
            tick += 1
            await asyncio.sleep(max(0.0, start + tick * TICK - time.monotonic()))
        if self.inflight is not None:
            try:
                await asyncio.wait_for(self.inflight, timeout=30)
            except Exception:
                pass

    def report(self) -> dict:
        reqs = self.requests[1:] if len(self.requests) > 1 else self.requests  # first one starts from idle
        minutes = self.ticks * TICK / 60
        r = {"robot": self.rid, "episode": self.ep.index, "ticks": self.ticks,
             "moving_fraction": self.executed / max(self.ticks, 1),
             "stall_ticks_per_min": self.stall_ticks / max(minutes, 1e-9),
             "stall_events_per_min": self.stall_events / max(minutes, 1e-9),
             "requests": len(self.requests),
             "rtt_ms": summary([q["rtt_ms"] for q in reqs]),
             "delay_ticks": summary([q["delay_ticks"] for q in reqs])}
        if self.mode == "async":
            r["on_time_fraction"] = float(np.mean([q["on_time"] for q in reqs])) if reqs else float("nan")
            r["stale_chunks"] = int(sum(q.get("stale_chunk", False) for q in reqs))
        return r


async def run_robots(args, n: int, mode: str, trigger: int):
    eps = load_episodes(args.traces)
    clients = make_clients(args, n)
    rng = random.Random(n)
    robots = []
    for i, c in enumerate(clients):
        robots.append(Robot(i, c, eps[i % len(eps)], mode, trigger, args.seconds, rng.random() * CHUNK * TICK))
    for c in clients:
        await c.__aenter__()
    try:
        await asyncio.gather(*(r.run(time.monotonic()) for r in robots))
    finally:
        for c in clients:
            await c.__aexit__(None, None, None)
    reps = [r.report() for r in robots]
    allreq = [q for r in robots for q in r.requests[1:]]
    agg = {"robots": n, "mode": mode, "trigger": trigger, "seconds": args.seconds,
           "servers": len(args.servers.split(",")) if not args.fake_latency_ms else args.fake_servers,
           "fake_latency_ms": args.fake_latency_ms or None,
           "moving_fraction": summary([r["moving_fraction"] for r in reps]),
           "stall_events_per_min": summary([r["stall_events_per_min"] for r in reps]),
           "rtt_ms": summary([q["rtt_ms"] for q in allreq]),
           "queue_ms": summary([q["queue_ms"] for q in allreq]),
           "delay_ticks": summary([q["delay_ticks"] for q in allreq]),
           "chunks_per_s": sum(len(r.requests) for r in robots) / args.seconds,
           "per_robot": reps}
    if mode == "async":
        agg["on_time_fraction"] = float(np.mean([q["on_time"] for q in allreq])) if allreq else float("nan")
        agg["stale_chunks"] = int(sum(q.get("stale_chunk", False) for q in allreq))
    return agg


def default_trigger(args) -> int:
    if args.trigger is not None:
        return args.trigger
    lat = args.fake_latency_ms or args.expected_ms
    return min(CHUNK - 1, math.ceil(lat / 1e3 / TICK) + 1)


async def main_async(args):
    if args.layer == "seq":
        res = await run_seq(args)
    elif args.layer == "loop":
        res = await run_robots(args, 1, args.mode, default_trigger(args))
    else:
        res = {"layer": "fleet", "sweep": []}
        for n in [int(x) for x in args.robots.split(",")]:
            r = await run_robots(args, n, args.mode, default_trigger(args))
            r.pop("per_robot")
            res["sweep"].append(r)
            print(json.dumps({k: r.get(k) for k in ("robots", "moving_fraction", "on_time_fraction", "rtt_ms",
                                                "chunks_per_s")}), flush=True)
    res["layer"] = args.layer
    print(json.dumps(res, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layer", choices=("seq", "loop", "fleet"))
    ap.add_argument("--servers", default="ws://127.0.0.1:8000")
    ap.add_argument("--traces", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--cold", type=int, default=5)
    ap.add_argument("--mode", choices=("sync", "async"), default="async")
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--trigger", type=int, default=None, help="async: request when this many actions are left")
    ap.add_argument("--expected-ms", type=float, default=1900, help="latency used to pick the default trigger")
    ap.add_argument("--robots", default="1,2,4")
    ap.add_argument("--fake-latency-ms", type=float, default=0)
    ap.add_argument("--fake-servers", type=int, default=1)
    ap.add_argument("--out", default="")
    ap.add_argument("--episodes", type=int, default=0, help="load only the first N traces")
    args = ap.parse_args()
    global EPISODE_LIMIT
    EPISODE_LIMIT = args.episodes or None
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
