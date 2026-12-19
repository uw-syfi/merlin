import importlib.util
import sys
import types
import torch
class _Dtype:
    def __init__(self, name: str, torch_dtype: torch.dtype, nbytes: int, unsigned: bool = False):
        self.name = name
        self.torch_dtype = torch_dtype
        self.nbytes = nbytes
        self.unsigned = unsigned

    def __repr__(self):
        return f"nl.{self.name}"
OPS_PKG = "merlin.serving.qwen3_8_flash_next.neuron.ops"


def ops_import_snapshot(pkg_name: str = OPS_PKG) -> tuple:
    """What `ops_import_restore` puts back: the package's attributes and the loaded module names. Take it before a
    fixture imports kernels under the mock `nki` (`_build_mock_nki_modules` installed in `sys.modules`)."""
    pkg = importlib.import_module(pkg_name)
    return pkg, dict(vars(pkg)), set(sys.modules)


def ops_import_restore(snap: tuple) -> None:
    """After a mock-nki fixture's own `sys.modules` restore: drop every `<pkg>.*` module first imported since
    `ops_import_snapshot`, delete the package attributes added since and put back the ones that changed. An import
    also binds the module as an attribute of its package, and `from <pkg> import <mod>` reads that attribute, not
    `sys.modules`: without this every later test in the process gets the mock-bound kernel module (plan 152's
    test-order leak: "'_thread._local' object has no attribute 'ctx'" at `program_ndim` under the real simulator)."""
    pkg, attrs, mods = snap
    for k in [k for k in sys.modules if k.startswith(pkg.__name__ + ".") and k not in mods]:
        del sys.modules[k]
    now = vars(pkg)
    for k in [k for k in now if k not in attrs]:
        delattr(pkg, k)
    for k, v in attrs.items():
        if k not in now or now[k] is not v:
            setattr(pkg, k, v)


_LOADED_MODS: dict[str, types.ModuleType] = {}


