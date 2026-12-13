"""NKI compile-cache keys cover each kernel's helper code (neuron/nki_cache_key.py), on CPU.

libtorch_neuronx_lite keys a compiled NKI kernel on its entry function's own source only, so an edit to a helper alone
reused the stale kernel (plan 2's j23 / j27). In a temp package with an entry that wraps a helper: the salted key
moves when the helper module or a helper function in the entry's file changes and stays put for an unchanged tree;
install() wraps the library's key function (a stand-in module here: a CPU host has no Neuron stack), and
runtime.backend() installs it before it registers the compile backend.
"""

from __future__ import annotations

import importlib
import inspect
import sys
import textwrap
import types

import pytest

from merlin.serving.qwen3_8_flash_next.neuron import nki_cache_key as K

ENTRY = '''
from {pkg}.helper import core


def _inner(x):
    return x + {inner}


def entry(x):
    return core(_inner(x))
'''
HELPER = '''
def core(x):
    return x * {k}
'''


def _load(tmp_path, pkg, inner=1, k=2):
    root = tmp_path / pkg
    root.mkdir(exist_ok=True)
    (root / "__init__.py").write_text("")
    (root / "kern.py").write_text(textwrap.dedent(ENTRY.format(pkg=pkg, inner=inner)))
    (root / "helper.py").write_text(textwrap.dedent(HELPER.format(k=k)))
    for m in [m for m in sys.modules if m == pkg or m.startswith(pkg + ".")]:
        del sys.modules[m]
    importlib.invalidate_caches()
    if str(tmp_path) not in sys.path:
        sys.path.insert(0, str(tmp_path))
    K.module_closure.cache_clear()
    return importlib.import_module(f"{pkg}.kern").entry


def _library_key(func, args, grid, frontend_name="T"):
    """What libtorch_neuronx_lite's create_nki_cache_key hashes: the entry's own source and its call signature."""
    return f"{inspect.getsource(func)}|{sorted(args)}|{grid}|{frontend_name}"


@pytest.fixture
def fake_lib(monkeypatch):
    """A stand-in libtorch_neuronx_lite (nki.nki_cache with the library-style key, compile.native_backend.register)
    and a fresh install state."""
    lib = types.ModuleType("libtorch_neuronx_lite")
    nki = types.ModuleType("libtorch_neuronx_lite.nki")
    cache = types.ModuleType("libtorch_neuronx_lite.nki.nki_cache")
    cache.create_nki_cache_key = _library_key
    comp = types.ModuleType("libtorch_neuronx_lite.compile")
    nb = types.ModuleType("libtorch_neuronx_lite.compile.native_backend")
    nb.register = lambda: "fake_backend"
    lib.nki, nki.nki_cache, lib.compile, comp.native_backend = nki, cache, comp, nb
    for m in (lib, nki, cache, comp, nb):
        monkeypatch.setitem(sys.modules, m.__name__, m)
    monkeypatch.setattr(K, "_INSTALLED", {"done": False, "orig": None})
    return cache


def test_helper_edits_change_the_key(tmp_path):
    pkg = "qfn_nki_key_tmp_a"
    keys = []
    for inner, k in ((1, 2), (1, 2), (1, 3), (5, 3)):  # same, same, helper module edited, helper function edited
        f = _load(tmp_path, pkg, inner, k)
        lib = _library_key(f, dict(x=1), (2,))
        keys.append((lib, K.salted_key(lib, f)))
    (o0, s0), (o1, s1), (o2, s2), (o3, s3) = keys
    assert o0 == o1 == o2  # the library's key: the entry's own source never changed (only the helper module did)
    assert s0 == s1  # an unchanged tree keeps its key (warm caches stay warm)
    assert s2 != s1 and s3 != s2  # a helper module edit / a helper function edit in the entry's file: new keys
    files = [p for _, p in K.module_closure(f"{pkg}.kern")]
    assert any(p.endswith("helper.py") for p in files) and any(p.endswith("kern.py") for p in files)
    assert K.salted_key(None, f) is None  # no library key (uncacheable): stays uncached


def test_install_wraps_the_library_key_once(tmp_path, fake_lib):
    assert not K.installed()
    assert K.install() and K.install()  # idempotent
    salted = fake_lib.create_nki_cache_key
    assert K.installed() and K._INSTALLED["orig"] is _library_key and salted is not _library_key
    pkg = "qfn_nki_key_tmp_b"
    got = []
    for k in (2, 2, 7):
        f = _load(tmp_path, pkg, 1, k)
        got.append((_library_key(f, dict(x=1), (2,)), salted(f, dict(x=1), (2,))))
    assert got[0][0] == got[2][0]  # the library would reuse the stale kernel
    assert got[0][1] == got[1][1] != got[2][1]  # the installed key does not


def test_backend_installs_before_registering(fake_lib, monkeypatch):
    monkeypatch.delitem(sys.modules, "merlin.serving.qwen3_8_flash_next.neuron.runtime", raising=False)
    rt = importlib.import_module("merlin.serving.qwen3_8_flash_next.neuron.runtime")
    try:
        assert not K.installed()
        assert rt.backend() == "fake_backend"
        assert K.installed()
    finally:
        sys.modules.pop("merlin.serving.qwen3_8_flash_next.neuron.runtime", None)


def test_engine_kernel_modules_have_a_source_backed_closure():
    """The salt of a real kernel module hashes its own file and the helper modules it imports."""
    files = dict(K.module_closure("merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_sharded_count_nki"))
    assert files and all(p.endswith(".py") for p in files.values())
    assert "merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_sharded_count_nki" in files
