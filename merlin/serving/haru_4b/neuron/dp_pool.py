"""Multi-core data-parallel worker pool across all 4 LNC=2 NeuronCores on 1x Trainium2.

Spawns ``num_replicas`` isolated worker processes (each pinned to one logical NeuronCore via
``NEURON_RT_VISIBLE_CORES`` and a distinct ``NEURON_RT_ROOT_COMM_ID``) and exposes the exact
same slot/session interface as ``HaruNeuronEngine`` so ``HaruDuplexServer`` scales across
the entire single Trainium2 chip seamlessly.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from typing import Any

import numpy as np

from ..config import HaruConfig
from ..session import DuplexConfig, Frame


def _replica_worker_main(
    replica_id: int,
    core_id: int,
    comm_port: int,
    checkpoint: str,
    batch_size: int,
    max_seq: int,
    codec_microbatch: int,
    req_q: mp.Queue,
    resp_q: mp.Queue,
) -> None:
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(core_id)
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{comm_port}"
    os.environ["NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS"] = "63"
    os.environ["TORCH_NEURONX_DYNAMO_BACKEND_ONLY"] = "1"
    os.environ["VLLM_NEURON_BACKEND"] = "neuron"

    from .engine import HaruNeuronEngine

    try:
        eng = HaruNeuronEngine(
            checkpoint,
            batch_size=batch_size,
            max_seq=max_seq,
            codec_microbatch=codec_microbatch,
            device_index=0,
            compile_graphs=True,
        )
        warm_s = eng.warmup()
        resp_q.put(("ready", replica_id, warm_s))
    except Exception as exc:
        resp_q.put(("init_error", replica_id, str(exc)))
        return

    while True:
        msg = req_q.get()
        if msg is None:
            break
        op = msg[0]
        try:
            if op == "start":
                _, local_slot, sid, sys_prompt, ref, cfg = msg
                frame = eng.start_session(local_slot, sid, sys_prompt, ref, cfg)
                resp_q.put(("ok", frame))
            elif op == "step":
                _, audio_map = msg
                frames = eng.step_batch(audio_map)
                resp_q.put(("ok", frames))
            elif op == "release":
                _, local_slot = msg
                eng.release_slot(local_slot)
                resp_q.put(("ok", None))
            elif op == "stats":
                resp_q.put(("ok", eng.stats()))
        except Exception as exc:
            resp_q.put(("err", str(exc)))


class HaruDPPool:
    """Data-parallel pool of ``num_replicas`` NeuronCore workers on one Trainium2 chip."""

    def __init__(
        self,
        checkpoint: str,
        num_replicas: int = 4,
        batch_per_replica: int = 8,
        max_seq: int = 4096,
        codec_microbatch: int = 8,
        base_comm_port: int = 61000,
    ):
        from pathlib import Path

        self.cfg = HaruConfig.from_file(Path(checkpoint) / "config.json")
        self.num_replicas = num_replicas
        self.batch_per_replica = batch_per_replica
        self.batch_size = num_replicas * batch_per_replica
        self.max_seq = max_seq
        self._occupied = [False] * self.batch_size

        ctx = mp.get_context("spawn")
        self._req_qs: list[mp.Queue] = []
        self._resp_qs: list[mp.Queue] = []
        self._procs: list[mp.Process] = []
        for r in range(num_replicas):
            rq, sq = ctx.Queue(), ctx.Queue()
            p = ctx.Process(
                target=_replica_worker_main,
                args=(r, r, base_comm_port + r * 200, checkpoint, batch_per_replica, max_seq, codec_microbatch, rq, sq),
                daemon=True,
            )
            p.start()
            self._req_qs.append(rq)
            self._resp_qs.append(sq)
            self._procs.append(p)

    def warmup(self) -> float:
        warm_times = []
        for r in range(self.num_replicas):
            status, rid, payload = self._resp_qs[r].get()
            if status != "ready":
                raise RuntimeError(f"replica {rid} failed to initialize: {payload}")
            warm_times.append(float(payload))
        return max(warm_times) if warm_times else 0.0

    def active_count(self) -> int:
        return sum(self._occupied)

    def allocate_slot(self) -> int | None:
        # Spread load evenly across replicas (least-loaded replica first)
        counts = [
            sum(self._occupied[r * self.batch_per_replica : (r + 1) * self.batch_per_replica])
            for r in range(self.num_replicas)
        ]
        for r in sorted(range(self.num_replicas), key=lambda i: counts[i]):
            base = r * self.batch_per_replica
            for local in range(self.batch_per_replica):
                if not self._occupied[base + local]:
                    self._occupied[base + local] = True
                    return base + local
        return None

    def release_slot(self, slot: int) -> None:
        r, local = divmod(slot, self.batch_per_replica)
        self._occupied[slot] = False
        self._req_qs[r].put(("release", local))
        self._resp_qs[r].get()

    def start_session(
        self,
        slot: int,
        session_id: str,
        system_prompt: str = "",
        reference: np.ndarray | None = None,
        config: DuplexConfig | None = None,
    ) -> Frame:
        r, local = divmod(slot, self.batch_per_replica)
        self._req_qs[r].put(("start", local, session_id, system_prompt, reference, config))
        status, payload = self._resp_qs[r].get()
        if status != "ok":
            raise RuntimeError(payload)
        return payload

    def step_batch(self, user_audio_by_slot: dict[int, np.ndarray]) -> dict[int, Frame]:
        by_rep: dict[int, dict[int, np.ndarray]] = {}
        for slot, pcm in user_audio_by_slot.items():
            r, local = divmod(slot, self.batch_per_replica)
            by_rep.setdefault(r, {})[local] = pcm
        # Dispatch to all participating replicas in parallel!
        for r, local_map in by_rep.items():
            self._req_qs[r].put(("step", local_map))
        out: dict[int, Frame] = {}
        for r in by_rep:
            status, payload = self._resp_qs[r].get()
            if status != "ok":
                raise RuntimeError(payload)
            base = r * self.batch_per_replica
            for local, frame in payload.items():
                out[base + local] = frame
        return out

    def stats(self) -> dict[str, Any]:
        return {
            "backend": f"neuron-dp{self.num_replicas}",
            "num_replicas": self.num_replicas,
            "batch_per_replica": self.batch_per_replica,
            "batch_size": self.batch_size,
            "max_seq": self.max_seq,
            "active_sessions": self.active_count(),
        }

    def close(self) -> None:
        for rq in self._req_qs:
            rq.put(None)
        for p in self._procs:
            p.join(timeout=10)
