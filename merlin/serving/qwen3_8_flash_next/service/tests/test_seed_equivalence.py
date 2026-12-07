"""Differential test: the service scheduler issues exactly the engine calls of the original seed serve.py loop.

The seed loop runs unmodified in a subprocess (`seed_loop_runner`) on the fake engine with a burst workload from the
seed's own `make_workload`; the service `Scheduler` gets the same requests as one batch of `new` records (ignore_eos,
as the seed). Both fake engines log every new_request / release / prefill_step (chunk, follow, shapes) /
decode_step (batches, shapes) call with the allocator state after it; the two logs must be identical.
"""

import json
import socket
import subprocess
import sys

import pytest

from merlin.serving.qwen3_8_flash_next.service.scheduler import Scheduler
from merlin.serving.qwen3_8_flash_next.service.tests.conftest import ROOT
from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import BLOCK, FakeEngine

try:  # EngineConfig's module needs one of the seed's model directories to exist
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
except StopIteration:  # pragma: no cover
    EngineConfig = None
from merlin.serving.qwen3_8_flash_next.neuron.engine import serve  # stdlib-only module scope; main_rank is not called here

CASES = {
    # Profile A shape: 8 DP groups, MTP k=1, 512-token budget/chunks, tight blocks and slots force admission waves
    "A": dict(n_groups=8, args=dict(mtp_k=1, prefill_buckets="128,256,512", max_batch_tokens=512, num_slots=9,
                                    num_blocks=300, requests=70, input="uniform:1:1500", output="uniform:1:48")),
    # Profile B shape: 4 DP groups, no MTP, 1024-token budget/chunks
    "B": dict(n_groups=4, args=dict(mtp_k=0, prefill_buckets="128,256,512,1024", max_batch_tokens=1024,
                                    num_slots=6, num_blocks=420, requests=50, input="uniform:1:3000",
                                    output="uniform:1:40")),
}


def seed_args(case, port, out):
    a = dict(cores="0-0", port=port, tp=1, ep=1, dp_mode="split", moe_dispatch="all_gather",
             tp_collective="reduce_scatter_all_gather", moe_a2a_cf=0.0, layers=48, granularity="block",
             decode_buckets="1,2,4,8,16", context_buckets="2048,4096", max_num_seqs=16, min_chunk=64,
             arrival="burst", seed=0, warmup=0, warmup_shapes="", profile_window="", log_every=100000,
             name="seed_equivalence", replica=0, replicas=1, sync_dir="", out=str(out))
    a.update(case["args"])
    return a


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(EngineConfig is None, reason="EngineConfig needs the seed model directory")
@pytest.mark.parametrize("name", sorted(CASES))
def test_service_scheduler_matches_seed_loop(name, tmp_path):
    case = CASES[name]
    port = free_port()
    a = seed_args(case, port, tmp_path / "seed_timeline.jsonl")
    out = tmp_path / "seed_calls.json"
    cfg = json.dumps(dict(n_groups=case["n_groups"], port=port, args=a))
    proc = subprocess.run([sys.executable, "-m", "merlin.serving.qwen3_8_flash_next.service.tests.seed_loop_runner", str(out), cfg],
                          cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    seed_calls = json.loads(out.read_text())["calls"]

    ecfg = EngineConfig(layers=tuple(range(a["layers"])), world=1, tp=1, ep=1, dp_mode="split",
                        moe_dispatch=a["moe_dispatch"], tp_collective=a["tp_collective"], moe_a2a_cf=0.0,
                        granularity="block", mtp_k=a["mtp_k"],
                        prefill_buckets=tuple(int(x) for x in a["prefill_buckets"].split(",")),
                        decode_buckets=(1, 2, 4, 8, 16), context_buckets=(2048, 4096),
                        num_slots=a["num_slots"], num_blocks=a["num_blocks"])
    eng = FakeEngine(ecfg, 0, 1, n_groups=case["n_groups"])
    sched = Scheduler(eng, ecfg, block=BLOCK, max_num_seqs=16, max_batch_tokens=a["max_batch_tokens"],
                      min_chunk=64)
    work = serve.make_workload(a["requests"], a["arrival"], a["input"], a["output"], a["seed"])
    sched.step([dict(op="new", rid=w["rid"], request_id=str(w["rid"]), prompt=w["prompt"], max_new=w["max_new"],
                     ignore_eos=True, eos=[]) for w in work])
    while not sched.idle():
        sched.step([])
    assert len(seed_calls) > 200
    assert {c["op"] for c in seed_calls} == {"new", "release", "prefill", "decode"}
    assert sum(c["op"] == "new" for c in seed_calls) == a["requests"]
    for i, (mine, seed) in enumerate(zip(eng.calls, seed_calls)):
        assert mine == seed, f"call {i} differs:\nservice {mine}\nseed    {seed}"
    assert len(eng.calls) == len(seed_calls)
