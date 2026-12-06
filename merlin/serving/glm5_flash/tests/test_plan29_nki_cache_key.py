"""Plan 29 (CPU): NKI compile-cache keys cover each kernel's helper code (`glmflash.neuron.nki_cache_key`).

- importing `glmflash.neuron.ops` wraps libtorch_neuronx_lite's `create_nki_cache_key` (central, once);
- in a temp package, an entry that wraps a helper (the `_slots2` / `moe_fp8_prefill` pattern): the library's own key
  stays the same when only the helper (another module) or a helper function in the entry's file changes, the salted key
  changes; an unchanged tree keeps its key;
- every NKI entry the engine's op modules register (`nki_hop.kernel_registry`, filled by every `wrap_nki`) has a
  source-backed module closure, and the installed key function is the salted one.
"""

from __future__ import annotations

import importlib
import sys
import textwrap

import pytest

nki_hop = pytest.importorskip("libtorch_neuronx_lite.nki.nki_hop")


@pytest.fixture
def lib_key(monkeypatch):
    """The installed (salted) key function and the library's original, with the platform / version lookups pinned
    (a CPU host has no Neuron runtime to report them)."""
    from libtorch_neuronx_lite.nki import nki_cache

    from merlin.serving.glm5_flash.neuron import nki_cache_key as K

    import merlin.serving.glm5_flash.neuron.ops  # noqa: F401  (installs)

    assert K.installed() and K._INSTALLED["orig"] is not None
    for name, val in (("get_platform_target", "trn2"), ("get_nki_version", "v"), ("get_neuronxcc_version", "c"),
                      ("get_libtorch_neuronx_lite_version", "l")):
        if hasattr(nki_cache, name):
            monkeypatch.setattr(nki_cache, name, lambda _v=val: _v)
    return nki_cache.create_nki_cache_key, K._INSTALLED["orig"], K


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
    return importlib.import_module(f"{pkg}.kern").entry


def test_helper_edits_change_the_key(tmp_path, lib_key):
    salted, orig, K = lib_key
    pkg = "plan29_tmp_kernels"
    keys = []
    for inner, k in ((1, 2), (1, 2), (1, 3), (5, 3)):  # same, same, helper module edited, helper function edited
        K.module_closure.cache_clear()
        f = _load(tmp_path, pkg, inner, k)
        args = dict(x=1)
        keys.append((orig(f, args, (2,), frontend_name="T"), salted(f, args, (2,), frontend_name="T")))
    (o0, s0), (o1, s1), (o2, s2), (o3, s3) = keys
    assert o0 is not None and s0 is not None
    assert o0 == o1 == o2 == o3  # the library's key: the entry's own source never changed
    assert s0 == s1  # an unchanged tree keeps its key (warm caches stay warm)
    assert s2 != s1 and s3 != s2  # a helper module edit / a helper function edit in the entry's file: new keys
    files = [p for _, p in K.module_closure(f"{pkg}.kern")]
    assert any(p.endswith("helper.py") for p in files) and any(p.endswith("kern.py") for p in files)


def test_every_registered_engine_kernel_is_covered(lib_key):
    salted, orig, K = lib_key
    # the op modules the engine imports; importing them builds (wrap_nki) every kernel the engine can launch
    for m in ("moe", "kda", "dsa", "mhc"):
        importlib.import_module(f"merlin.serving.glm5_flash.neuron.ops.{m}")
    from libtorch_neuronx_lite.nki import nki_cache

    assert nki_cache.create_nki_cache_key is salted and getattr(salted, "__glm_salted__", False)
    reg = nki_hop.kernel_registry
    funcs = []
    i = 0
    while True:
        try:
            funcs.append(reg.get_func(i))
        except (IndexError, KeyError):
            break
        i += 1
    names = {f"{f.__module__}.{f.__qualname__}" for f in funcs}
    assert len(funcs) >= 20, names
    # (plan 23: plan 13's slot kernels are not in this tree; plan 5's pipelined KDA prefill kernel is a wrapper too)
    for want in ("kda_prefill_nki.kda_prefill_tkg2", "moe_fp8_prefill_nki.moe_fp8_prefill_ipq",
                 "moe_fp8_nki.moe_fp8_rows_tkg", "mhc_nki.hc_post_pre_norm_tkg"):
        assert any(n.endswith(want) for n in names), (want, sorted(names))
    for f in funcs:
        files = K.module_closure(f.__module__)
        assert files and files[0][1].endswith(".py"), f  # a source file backs the salt
        assert any(name == f.__module__ for name, _ in files), (f, files)
        assert len(K.source_salt(f)) == 32


def test_the_library_compile_path_uses_the_salted_key(tmp_path, lib_key, monkeypatch):
    """`nki_compile.compile_nki` (what every NKI HOP lowering calls) looks the key function up at call time: with the
    cache lookup stubbed, the key it asks for is the salted one, and it moves when only a helper module changes."""
    from libtorch_neuronx_lite.nki import nki_cache, nki_compile

    salted, orig, K = lib_key
    seen = []
    monkeypatch.setattr(nki_cache, "compile_with_cache", lambda key, fn: seen.append(key) or "stub")
    pkg = "plan29_tmp_kernels_b"
    for k in (2, 7):
        K.module_closure.cache_clear()
        f = _load(tmp_path, pkg, 1, k)
        assert nki_compile.compile_nki(f, dict(x=1), (2,)) == "stub"
    assert len(seen) == 2 and None not in seen and seen[0] != seen[1], seen
    K.module_closure.cache_clear()
    f = _load(tmp_path, pkg, 1, 7)
    front = nki_compile._resolve_lite_frontend_cls(False).__name__
    assert seen[1] == salted(f, dict(x=1), (2,), frontend_name=front)
