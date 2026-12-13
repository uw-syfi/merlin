"""Test-only: run the ORIGINAL seed scheduler loop (`flashnext.neuron.engine.serve.main_rank`) on the fake engine.

Stand-ins for `flashnext.neuron.runtime` and `flashnext.neuron.engine.engine` are registered before `serve` is
imported, so the frozen engine, the device runtime and torch-neuronx are never loaded (asserted); the host allocator
(`state.Alloc`, CPU torch only) is the real one, as in the fake engine. One gloo rank (world size 1) carries the seed's broadcast/barrier calls.

    python -m flashnext.service.tests.seed_loop_runner OUT.json '<json config>'
"""

import json
import sys
import types
from argparse import Namespace


def main(out_path: str, cfg_json: str) -> None:
    cfg = json.loads(cfg_json)
    import merlin.serving.qwen3_8_flash_next.neuron as _fn_neuron
    import merlin.serving.qwen3_8_flash_next.neuron.engine as _fn_engine
    from merlin.serving.qwen3_8_flash_next.service.tests import fake_engine as fe

    engines = []

    class SeedLoopFakeEngine(fe.FakeEngine):
        def __init__(self, ecfg, rank, world, device=None, group=None, log=print):
            super().__init__(ecfg, rank, world, log=log, n_groups=cfg["n_groups"])
            engines.append(self)

    stand_ins = {"merlin.serving.qwen3_8_flash_next.neuron.runtime": types.ModuleType("merlin.serving.qwen3_8_flash_next.neuron.runtime"),
                 "merlin.serving.qwen3_8_flash_next.neuron.engine.engine": types.ModuleType("merlin.serving.qwen3_8_flash_next.neuron.engine.engine")}
    stand_ins["merlin.serving.qwen3_8_flash_next.neuron.engine.engine"].Engine = SeedLoopFakeEngine
    for name, mod in stand_ins.items():
        assert name not in sys.modules, name
        sys.modules[name] = mod
    _fn_neuron.runtime = stand_ins["merlin.serving.qwen3_8_flash_next.neuron.runtime"]
    _fn_engine.engine = stand_ins["merlin.serving.qwen3_8_flash_next.neuron.engine.engine"]

    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{cfg['port']}", rank=0, world_size=1)
    from merlin.serving.qwen3_8_flash_next.neuron.engine import serve

    serve.main_rank(0, 1, Namespace(**cfg["args"]))
    assert "libtorch_neuronx_lite" not in sys.modules
    assert sys.modules["merlin.serving.qwen3_8_flash_next.neuron.engine.engine"] is stand_ins["merlin.serving.qwen3_8_flash_next.neuron.engine.engine"]
    with open(out_path, "w") as f:
        json.dump(dict(calls=engines[0].calls), f)
    dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
