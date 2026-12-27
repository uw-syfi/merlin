"""Constructor audit of the Ergo AgentX evaluator.

Loaded through PYTHONPATH in the service process tree. When ERGO_CONSTRUCTOR_AUDIT is set, it wraps only
`merlin.serving.ergo.neuron.engine.model.ErgoEngine.__init__` (any signature) and appends one JSON line per constructed engine: the
process's NEURON_RT_VISIBLE_CORES, the class and module of the ops object the engine was built with, the layout the
engine reports (`self.layout`, if it has one), pid / ppid. It wraps the DSPARK drafter's constructor
(`merlin.serving.ergo.dspark.drafter.Drafter`) the same way and records its attention window and draft length. It wraps
no step, so the candidate may change the engine's
step API freely; it only proves which engines ran in which processes on which logical cores, and that none of them
was built over the CPU reference ops. It also records each weight layout (`shards.json`) a process opens, once per
process: reading one takes less time than the once-a-second scan of weights.py needs to see it.
"""
import functools
import importlib.abc
import importlib.machinery
import json
import os
import sys
import time


def _record(value):
    path = os.environ.get("ERGO_CONSTRUCTOR_AUDIT")
    if not path:
        return
    raw = (json.dumps(dict(value, pid=os.getpid(), ppid=os.getppid(), unix=time.time()), default=str) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, raw)
    finally:
        os.close(fd)


def _layout(obj):
    lay = getattr(obj, "layout", None)
    for name in ("to_dict", "_asdict"):
        if lay is not None and hasattr(lay, name):
            try:
                return getattr(lay, name)()
            except Exception:  # noqa: BLE001
                return repr(lay)
    return None if lay is None else repr(lay)


ENGINE, DRAFTER = "merlin.serving.ergo.neuron.engine.model", "merlin.serving.ergo.dspark.drafter"


def _wrap_drafter(module):
    ctor = module.Drafter.__init__

    @functools.wraps(ctor)
    def init(self, *args, **kwargs):
        ctor(self, *args, **kwargs)
        _record(dict(type="drafter", visible_cores=os.environ.get("NEURON_RT_VISIBLE_CORES"), cls=type(self).__name__,
                     window=getattr(self, "window", None), draft_tokens=getattr(self, "n", None)))

    module.Drafter.__init__ = init


_LAYOUTS = set()


def _opened(event, args):
    if event != "open" or not isinstance(args[0], (str, os.PathLike)):
        return
    path = os.fspath(args[0])
    if isinstance(path, str) and os.path.basename(path) == "shards.json" and path not in _LAYOUTS:
        _LAYOUTS.add(path)
        _record(dict(type="layout", path=os.path.realpath(path)))


class _Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        if module.__name__ == DRAFTER:
            return _wrap_drafter(module)
        cls = module.ErgoEngine
        ctor = cls.__init__

        @functools.wraps(ctor)
        def init(self, *args, **kwargs):
            ctor(self, *args, **kwargs)
            ops = getattr(self, "ops", None)
            if ops is None:
                ops = kwargs.get("ops", args[2] if len(args) > 2 else None)
            _record(dict(type="constructed", visible_cores=os.environ.get("NEURON_RT_VISIBLE_CORES"),
                         ops_class=type(ops).__name__, ops_module=type(ops).__module__, layout=_layout(self),
                         module=module.__file__))

        cls.__init__ = init


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in (ENGINE, DRAFTER):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec and spec.loader:
            spec.loader = _Loader(spec.loader)
        return spec


# This file shadows the image's own sitecustomize (first on sys.path), so it repeats what that one does: the persistent
# compile cache stores NKI artifacts by their /var/tmp/nki-intermediate-cache path, which points into /vibesys/cache.
if os.path.isdir("/vibesys/cache"):
    try:
        os.makedirs("/vibesys/cache/nki-intermediate-cache", exist_ok=True)
    except OSError:
        pass

if os.environ.get("ERGO_CONSTRUCTOR_AUDIT"):
    sys.meta_path.insert(0, _Finder())
    sys.addaudithook(_opened)
