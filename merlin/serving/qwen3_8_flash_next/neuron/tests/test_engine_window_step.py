"""CPU: Engine.prefill_windows / _window_inputs host logic (PD_PREFILL_4C's varlen windows) on a device-free engine
shell: per-window inputs, block allocation over consecutive chunks of one request in one step, ngram contexts,
MoE live rows, ids per window and request advance (the forward is a stand-in returning row ids)."""

import importlib.util
import sys
import types
from types import SimpleNamespace

import torch

_STUB = importlib.util.find_spec("libtorch_neuronx_lite") is None
if _STUB:  # CPU host: engine.py imports the runtime module (dropped again below: other tests probe for the real one)
    sys.modules["libtorch_neuronx_lite"] = types.ModuleType("libtorch_neuronx_lite")

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc  # noqa: E402

if _STUB:
    del sys.modules["libtorch_neuronx_lite"]
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES


def _shell(own=1):
    ecfg = EngineConfig(**dict(PROFILES["PD_PREFILL_4C"].engine_kwargs(), context_buckets=(65536,)))
    cfg = SimpleNamespace(eos_token_id=7, ngram_size=3)
    e = Engine.__new__(Engine)
    e.ecfg, e.cfg, e.window, e.n_groups, e.own, e.kv_shards, e.kv_shard = ecfg, cfg, 512, 4, own, 2, 1
    e.world, e.lay, e.dev, e.ple_host, e._hold, e.forwards = 16, prog.layout_of(ecfg), "cpu", None, [], []
    e.state = SimpleNamespace(allocs=[Alloc(ecfg, cfg, g) for g in range(4)])
    seen = {}

    def run_regions(key, inputs, keep=False, hold=()):
        seen.update(inputs)
        W = inputs["last_row"].shape[0]
        # next ids [world, W]: group g's rows hold 1000 g + window's last_row (same on its 4 TP ranks)
        ids = torch.stack([torch.tensor([1000 * (r // 4)] * W) + inputs["last_row"] for r in range(16)])
        e._fwd = dict(phase="prefill")
        return {"next_ids": ids}

    e.run_regions = run_regions
    e._finish = lambda env, name, **k: env[name]
    return e, seen


def test_window_step_inputs_and_advance():
    e, seen = _shell(own=1)
    A = [e.state.allocs[g] for g in range(4)]
    r1, r2 = A[1].new_request(), A[1].new_request()
    r0 = A[0].new_request()
    r1.seq_len, r1.ngram_ctx = 64, [5, 6]  # continues at position 64
    t1, t2 = list(range(100, 100 + 700)), [9, 8, 7]
    wins = [[(r0, [1] * 512), None, None, None],
            [(r1, t1[:512]), (r1, t1[512:]), (r2, t2), None],
            [None] * 4, [None] * 4]
    out, env = e.prefill_windows(wins)
    W = 4
    assert seen["positions"].tolist()[:2] == [64, 65] and seen["positions"][512].item() == 64 + 512
    assert seen["positions"][1024].item() == 0 and seen["positions"][1536].item() == 0  # r2 fresh, pad window
    assert seen["seq_end"].tolist() == [64 + 512, 64 + 700, 3, 0] and seen["n_valid"].tolist() == [512, 188, 3, 0]
    assert seen["last_row"].tolist() == [511, 512 + 187, 1024 + 2, 1536]
    assert seen["slot"].tolist() == [r1.slot, r1.slot, r2.slot, 0]
    assert seen["block_table"].shape == (W, 65536 // 64) and seen["ids"].shape == (2048,)
    assert seen["ids"][512:512 + 188].tolist() == t1[512:] and seen["ids"][512 + 188:1024].eq(0).all()
    # the MoE row mask: (group, window)-major
    live = seen["moe_live"].view(4, W, 512)[:, :, 0].tolist()
    assert live == [[1, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    # blocks for positions [64, 764) of r1 (24 logical blocks) and 1 block of r2; owner-only per shard
    assert len(r1.blocks) == -(-764 // 32) and len(r2.blocks) == 1
    assert out[1] == [1000 + 511, 1000 + 699, 1000 + 1026, None] and out[0][0] == 511 and out[2] == [None] * 4
    assert r1.seq_len == 764 and r1.next_tok == 1000 + 699 and r2.seq_len == 3 and r0.seq_len == 512
    assert r1.ngram_ctx == t1[-2:]
    # a repeat (advance False) rebuilds the same inputs; read False returns the env unread
    before = (r1.seq_len, list(r1.blocks))
    out2, _ = e.prefill_windows([[None] * 4, [(r1, t1[:10]), None, None, None], [None] * 4, [None] * 4],
                                advance=False)
    assert (r1.seq_len, r1.blocks[:len(before[1])]) == (before[0], before[1]) and out2[1][0] == 1000 + 9
    assert seen["positions"][0].item() == 764
    none, env3 = e.prefill_windows([[None] * 4] * 4, advance=False, read=False)
    assert none is None and "next_ids" in env3
