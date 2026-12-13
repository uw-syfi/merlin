"""Trusted constructor audit of the Qwen3.8-Flash-Next AgentX tasks (a copy of the GLM-5.3-Flash tasks' audit).

Loaded through PYTHONPATH in the service process tree. When QWEN_CONSTRUCTOR_AUDIT is set, it wraps only
`merlin.serving.qwen3_8_flash_next.neuron.engine.engine.Engine.__init__` (any signature) and appends one JSON line per
constructed engine: rank, world, visible core, the EngineConfig, weight and pool bytes. It does not wrap or replay any
engine step, so the candidate may change the engine's step API; it only proves which engine ranks actually ran on
which logical cores, with which layers and how many weight bytes.
"""
import functools
import importlib.abc
import importlib.machinery
import json
import os
import sys
import time

TARGET = "merlin.serving.qwen3_8_flash_next.neuron.engine.engine"


def _record(value):
    path = os.environ.get("QWEN_CONSTRUCTOR_AUDIT")
    if not path:
        return
    raw = (json.dumps(dict(value, pid=os.getpid(), unix=time.time()), default=str) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, raw)
    finally:
        os.close(fd)


def _config_dict(cfg):
    for name in ("to_dict", "_asdict"):
        if hasattr(cfg, name):
            return getattr(cfg, name)()
    if hasattr(cfg, "__dataclass_fields__"):
        import dataclasses
        return dataclasses.asdict(cfg)
    return dict(vars(cfg))


class _Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        cls = module.Engine
        ctor = cls.__init__

        @functools.wraps(ctor)
        def init(self, ecfg, rank, world, *args, **kwargs):
            ctor(self, ecfg, rank, world, *args, **kwargs)
            _record(dict(type="constructed", rank=rank, world=world,
                         visible_cores=os.environ.get("NEURON_RT_VISIBLE_CORES"),
                         config=_config_dict(ecfg), module=module.__file__,
                         weight_bytes=getattr(self, "weight_bytes", None),
                         pool_bytes=getattr(self, "pool_bytes", None)))

        cls.__init__ = init


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec and spec.loader:
            spec.loader = _Loader(spec.loader)
        return spec


if os.environ.get("QWEN_CONSTRUCTOR_AUDIT"):
    sys.meta_path.insert(0, _Finder())
