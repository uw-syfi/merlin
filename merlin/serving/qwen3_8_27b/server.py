"""Qwen3.8-27B serving entrypoint (from scratch, TorchNeuron, TP=4).

    python3 server.py --model-path /model --host 127.0.0.1 --port 8000

Without LOCAL_RANK this process execs ``torchrun`` (staying in the caller's process
group, so SIGTERM to the group stops every worker).  Under torchrun each rank loads
its weight shard onto its logical NeuronCore; rank 0 also serves HTTP and schedules.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.environ.get("MODEL_PATH", "/model"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tp", type=int, default=4)
    return ap.parse_args()


def launch(args):
    env = dict(os.environ)
    env.setdefault("TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION", "1")
    env.setdefault("OMP_NUM_THREADS", "3")
    env.setdefault("PYTHONUNBUFFERED", "1")
    argv = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={args.tp}",
        os.path.join(HERE, "server.py"), "--model-path", args.model_path, "--host", args.host,
        "--port", str(args.port), "--tp", str(args.tp),
    ]
    os.execvpe(argv[0], argv, env)


def main():
    args = parse()
    if "LOCAL_RANK" not in os.environ:
        launch(args)
    sys.path.insert(0, HERE)
    from merlin.serving.qwen3_8_27b.main import run_rank

    run_rank(args)


if __name__ == "__main__":
    main()
