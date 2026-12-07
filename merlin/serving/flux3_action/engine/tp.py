"""Tensor-parallel DiT for the serving engine: one request's DiT on `tp` logical NeuronCores.

The engine process is rank 0: it keeps the host stages, the text encoder and the VAE, and owns
DiT rank 0 on ``neuron:0``. Ranks 1..tp-1 are worker processes started here, one per core
``neuron:r``; each loads the checkpoint, keeps only its slices of the block weights
(``flux3_step.shard_weight``: heads and MLP features split over the ranks) plus the small weights,
and runs the same megakernel as rank 0. The kernel's DiT blocks all-reduce their out-projection
partials with NKI collectives over the ranks, so every rank ends with the same outputs; rank 0
returns its copy.

Per request rank 0 sends the inputs that change (text contexts, VAE latent, state, noise: ~8 MB)
to the workers over a host (gloo) group; weights never move after loading. All ranks must issue
the same kernels in the same order, so every command (build a text bucket, run, stop) goes to
every worker.

Needs NEURON_RT_VISIBLE_CORES covering cores 0..tp-1 for the whole process tree.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time

import torch

# per-request inputs, in broadcast order (all CPU tensors on the wire)
REQUEST_KEYS = ("text", "null_text", "video_cond", "state", "video_noise", "action_noise")
CMD_BUILD, CMD_RUN, CMD_STOP = 1, 2, 3


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init_group(rank: int, tp: int):
    import torch.distributed as dist

    dist.init_process_group("neuron", rank=rank, world_size=tp)
    torch.neuron.set_device(rank)
    return dist.new_group(backend="gloo")


def _load_rank_weights(dit_path: str, rank: int, tp: int, device: str) -> dict:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "megakernel"))
    import flux3_step

    from .weights import load_dit

    w = load_dit(dit_path)
    out = {}
    for k in list(w):
        out[k] = flux3_step.shard_weight(k, w.pop(k), rank, tp).to(device)
    return out


def _build(case_params: dict, text_tokens: int, null_tokens: int, submission_dir: str, rank: int, tp: int,
           device: str):
    import importlib.util

    import flux3_step

    flux3_step.JSTACK = int(os.environ.get("FLUX3_JSTACK", "28"))
    spec = importlib.util.spec_from_file_location(f"flux3_submission_tp_{text_tokens}_{null_tokens}",
                                                  os.path.join(submission_dir, "submission.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    params = case_params | {"text_tokens": text_tokens, "null_text_tokens": null_tokens}
    # weights are passed pre-sharded: the submission must not shard them again
    ex = {"device": device, "rank": rank, "tp_rank": rank, "world_size": tp, "weights_sharded": True}
    return mod.build({"params": params, "execution": ex})


def _recv_request(group, shapes: dict, device: str) -> dict:
    import torch.distributed as dist

    out = {}
    for k in REQUEST_KEYS:
        shape, dtype = shapes[k]
        t = torch.empty(shape, dtype=dtype)
        dist.broadcast(t, src=0, group=group)
        out[k] = t.to(device)
    return out


def _worker(rank: int, tp: int, port: int, dit_path: str, submission_dir: str, case_params: dict):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(tp))
    import torch.distributed as dist

    group = _init_group(rank, tp)
    device = f"neuron:{rank}"
    weights = _load_rank_weights(dit_path, rank, tp, device)
    sys.path.insert(0, submission_dir)
    kernels = {}
    dist.barrier(group=group)  # weights resident on every rank
    while True:
        hdr = torch.zeros(3, dtype=torch.int64)
        dist.broadcast(hdr, src=0, group=group)
        cmd, nt, nn = (int(v) for v in hdr)
        if cmd == CMD_STOP:
            break
        if cmd == CMD_BUILD:
            kernels[(nt, nn)] = _build(case_params, nt, nn, submission_dir, rank, tp, device)
            continue
        inputs = _recv_request(group, _request_shapes(case_params, nt, nn), device)
        out = kernels[(nt, nn)](weights | inputs)
        torch.neuron.synchronize()
        del out
    dist.barrier(group=group)
    dist.destroy_process_group()


def _request_shapes(p: dict, nt: int, nn: int) -> dict:
    grid = p["latent_height"] * p["latent_width"]
    return {"text": ((nt, p["context_dim"]), torch.bfloat16), "null_text": ((nn, p["context_dim"]), torch.bfloat16),
            "video_cond": ((grid, p["latent_channels"]), torch.bfloat16),
            "state": ((p["action_dim"],), torch.float32),
            "video_noise": ((p["pred_frames"] * grid, p["latent_channels"]), torch.float32),
            "action_noise": ((p["chunk"], p["action_dim"]), torch.float32)}


class DiTGroup:
    """Rank 0's handle on the tensor-parallel DiT. ``weights`` are rank 0's (sharded) weights on
    ``neuron:0``; ``kernel(nt, nn)`` returns a callable with the single-core kernel's contract."""

    def __init__(self, dit_path: str, tp: int, submission_dir: str, case_params: dict, log=print):
        import torch.distributed as dist

        self.tp, self.submission_dir, self.params, self.log = tp, submission_dir, case_params, log
        port = _free_port()
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK="0", WORLD_SIZE=str(tp))
        # workers are fresh interpreters running this module (not multiprocessing: spawn would
        # re-run the caller's __main__, e.g. a bench script without a main guard)
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))))
        cfg = json.dumps({"tp": tp, "port": port, "dit_path": dit_path, "submission_dir": submission_dir,
                          "case_params": case_params})
        self.procs = [subprocess.Popen([sys.executable, "-m", "merlin.serving.flux3_action.engine.tp", str(r), cfg],
                                       cwd=root) for r in range(1, tp)]
        t0 = time.perf_counter()
        self.group = _init_group(0, tp)
        self.device = "neuron:0"
        self.weights = _load_rank_weights(dit_path, 0, tp, self.device)
        dist.barrier(group=self.group)
        log(f"engine: tensor-parallel DiT over {tp} cores, weights resident in {time.perf_counter() - t0:.0f} s "
            f"(rank 0: {sum(v.numel() * v.element_size() for v in self.weights.values()) / 1e9:.2f} GB)")
        self._kernels = {}

    def _send(self, cmd: int, nt: int = 0, nn: int = 0):
        import torch.distributed as dist

        dist.broadcast(torch.tensor([cmd, nt, nn], dtype=torch.int64), src=0, group=self.group)

    def kernel(self, nt: int, nn: int):
        key = (nt, nn)
        if key not in self._kernels:
            self._send(CMD_BUILD, nt, nn)
            sys.path.insert(0, self.submission_dir)
            k = _build(self.params, nt, nn, self.submission_dir, 0, self.tp, self.device)
            self.log(f"engine: built the tensor-parallel DiT kernel for text buckets {key}")
            self._kernels[key] = k
        k = self._kernels[key]

        def run(inputs: dict) -> dict:
            import torch.distributed as dist

            self._send(CMD_RUN, nt, nn)
            shapes = _request_shapes(self.params, nt, nn)
            for name in REQUEST_KEYS:
                t = inputs[name].detach().to("cpu", shapes[name][1]).contiguous()
                assert tuple(t.shape) == shapes[name][0], (name, tuple(t.shape))
                dist.broadcast(t, src=0, group=self.group)
            return k(self.weights | {name: inputs[name] for name in REQUEST_KEYS})
        return run

    def close(self):
        import torch.distributed as dist

        self._send(CMD_STOP)
        dist.barrier(group=self.group)
        for p in self.procs:
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
        dist.destroy_process_group()


if __name__ == "__main__":  # a worker rank: python -m merlin.serving.flux3_action.engine.tp RANK CONFIG_JSON
    _c = json.loads(sys.argv[2])
    _worker(int(sys.argv[1]), _c["tp"], _c["port"], _c["dit_path"], _c["submission_dir"], _c["case_params"])
