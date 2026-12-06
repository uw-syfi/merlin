"""Plan 29: NKI compile-cache keys that cover every kernel's helper code.

libtorch_neuronx_lite caches each compiled NKI kernel (`nki_compile.compile_nki` -> `nki_cache.create_nki_cache_key`)
under NEURON_LIBTORCH_CACHE_ROOT (the task image: /cache/libtorch, persistent and shared by every check, measure and
job that does not override it). Its key covers the ENTRY function's own source (`inspect.getsource(func)`), its file's
basename and qualname, the argument shapes, the grid and the tool versions, but not the helpers the entry calls. Most of
this repository's entry points are thin wrappers (`moe_fp8_slots3h_tkg` -> `_slots2`, `moe_fp8_prefill_ipq` ->
`moe_fp8_prefill`, ...), so a commit that changes only a helper reuses the kernel compiled for an earlier commit whose
wrapper text was the same (plan 19's j116).

`install()` (run when `glmflash.neuron` is imported) wraps `create_nki_cache_key` once, centrally, for every NKI
entry this process compiles: the library's key is combined with `source_salt(func)`, a SHA-256 over the source files
of the entry's module and of every module of the same top-level package it imports, transitively (for this
repository's kernels: the kernel file itself; for nkilib's kernels: their nkilib modules). Any edit to the kernel file or
to a helper module it imports gives a new key; an unchanged tree keeps its keys (warm caches stay warm). Nothing is
purged: old entries stay in the cache under their old keys. `GLM_NKI_KEY_SALT=0` disables the wrap (diagnosis only).
"""

from __future__ import annotations

import ast
import functools
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

_INSTALLED = {"done": False, "orig": None}
ENV_OFF = "GLM_NKI_KEY_SALT"


def _module_file(name: str) -> Path | None:
    mod = sys.modules.get(name)
    f = getattr(mod, "__file__", None)
    if f is None:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            return None
        f = getattr(spec, "origin", None) if spec else None
    if not f or not str(f).endswith(".py") or not os.path.exists(f):
        return None
    return Path(f)


def _imports(path: Path, modname: str) -> list[str]:
    """Absolute names of the modules `path` imports (relative imports resolved against `modname`)."""
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError):
        return []
    pkg = modname.rpartition(".")[0] if path.name != "__init__.py" else modname
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = pkg.split(".")
                up = parts[: len(parts) - (node.level - 1)] if node.level > 1 else parts
                base = ".".join(up + ([base] if base else []))
            out.append(base)
            out += [f"{base}.{a.name}" for a in node.names]  # `from pkg import submodule`
    return [n for n in out if n]


@functools.lru_cache(maxsize=None)
def module_closure(modname: str) -> tuple[tuple[str, str], ...]:
    """((module name, file path), ...) of `modname` and every module of its top-level package it imports, transitively
    (sorted; files that cannot be found are skipped)."""
    top = modname.split(".")[0]
    seen, todo, out = set(), [modname], []
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        f = _module_file(name)
        if f is None:
            continue
        out.append((name, str(f)))
        todo += [n for n in _imports(f, name) if n.split(".")[0] == top and n not in seen]
    return tuple(sorted(out))


def _file_hash(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_salt(func) -> str:
    """SHA-256 (hex, 32 chars) over the source files of `func`'s module closure (`module_closure`), or over the
    function's code object when its module has no source file."""
    modname = getattr(func, "__module__", None) or ""
    files = module_closure(modname) if modname else ()
    h = hashlib.sha256()
    if files:
        for name, path in files:
            h.update(name.encode() + b"\0" + _file_hash(path).encode() + b"\0")
    else:
        code = getattr(func, "__code__", None)
        h.update(code.co_code if code is not None else repr(func).encode())
    return h.hexdigest()[:32]


def salted_key(base: str | None, func) -> str | None:
    if base is None:
        return None
    return hashlib.md5(f"{base}|{source_salt(func)}".encode()).hexdigest()[:32]


def install() -> bool:
    """Wrap libtorch_neuronx_lite's `create_nki_cache_key` (once). True when installed (or already), False on a host
    without libtorch_neuronx_lite or when GLM_NKI_KEY_SALT=0."""
    if _INSTALLED["done"]:
        return True
    if os.environ.get(ENV_OFF, "1") == "0":
        return False
    try:
        from libtorch_neuronx_lite.nki import nki_cache
    except Exception:  # noqa: BLE001 - CPU-only host without the Neuron stack
        return False
    orig = nki_cache.create_nki_cache_key

    @functools.wraps(orig)
    def create_nki_cache_key(func, *args, **kwargs):
        return salted_key(orig(func, *args, **kwargs), func)

    create_nki_cache_key.__glm_salted__ = True
    nki_cache.create_nki_cache_key = create_nki_cache_key
    _INSTALLED.update(done=True, orig=orig)
    return True


def installed() -> bool:
    try:
        from libtorch_neuronx_lite.nki import nki_cache
    except Exception:  # noqa: BLE001
        return False
    return bool(getattr(nki_cache.create_nki_cache_key, "__glm_salted__", False))
