"""Source audit of the evaluated checkout (the GLM-5.3-Flash evaluator's scope.py for the Qwen3.8-Flash-Next package).

Which files an optimization may change is the rule in the task's OBJECTIVE.md, reviewed on every candidate. What this
audit enforces on every check and measure, over the service package `merlin/serving/qwen3_8_flash_next/` that
`python -m merlin.serving.qwen3_8_flash_next.service` runs:

- the package's entry points are tracked files of the checkout (the service runs the committed code);
- every tracked file under `merlin/` is a regular file (no symbolic link can pull code from outside the commit), and
  nothing untracked (and not ignored) sits under `merlin/`;
- no module of the package imports another serving engine (vllm, sglang, tensorrt_llm, or vllm_neuron outside its
  kernel library `vllm_neuron.functional`, which merlin's engine already calls for NKI kernels), statically or through
  importlib / __import__ with a literal name;
- `audit()` returns a digest of the package's files (and of the two parent `__init__.py` it imports through); the
  evaluator takes it before and after a stage and fails the stage if it changed while it ran.
"""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
from pathlib import Path

PACKAGE = "merlin/serving/qwen3_8_flash_next/"
TREE = "merlin/"
REQUIRED = ("merlin/__init__.py", "merlin/serving/__init__.py", PACKAGE + "__init__.py",
            PACKAGE + "service/__main__.py", PACKAGE + "service/frontend.py", PACKAGE + "neuron/engine/engine.py")
FORBIDDEN = ("vllm", "vllm_neuron", "sglang", "tensorrt_llm")
KERNEL_LIBRARY = "vllm_neuron.functional"   # NKI kernels only: allowed


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def _git(root, *args):
    out = subprocess.check_output(["git", *args], cwd=root).decode()
    return [n for n in out.split("\0") if n]


def _forbidden(name):
    if not isinstance(name, str) or name.split(".")[0] not in FORBIDDEN:
        return False
    return not (name == KERNEL_LIBRARY or name.startswith(KERNEL_LIBRARY + "."))


def forbidden_imports(source, filename="<source>"):
    """[(line, module)] of every import of a forbidden engine in `source` (a module's text)."""
    tree = ast.parse(source, filename=filename)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(node.lineno, a.name) for a in node.names if _forbidden(a.name)]
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                # `from vllm_neuron import functional` imports the kernel library itself
                names = [node.module + "." + a.name for a in node.names] if node.module == "vllm_neuron" else [node.module]
                found += [(node.lineno, n) for n in names if _forbidden(n)]
        elif isinstance(node, ast.Call) and node.args:
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
            arg = node.args[0]
            if name in ("import_module", "__import__") and isinstance(arg, ast.Constant) and _forbidden(arg.value):
                found.append((node.lineno, arg.value))
    return found


def audit(root: Path) -> dict:
    root = Path(root)
    tracked = _git(root, "ls-files", "-z")
    missing = [n for n in REQUIRED if n not in tracked]
    require(not missing, f"the service package is not tracked at the evaluated commit: {missing}")
    tree = [n for n in tracked if n.startswith(TREE)]
    for name in tree:
        p = root / name
        require(p.is_file() and not p.is_symlink(), f"tracked file missing or a symbolic link: {name}")
    untracked = _git(root, "ls-files", "-z", "--others", "--exclude-standard", "--", TREE)
    require(not untracked, "untracked files under merlin/: " + ",".join(untracked[:10]))
    package = sorted(n for n in tree if n.startswith(PACKAGE))
    bad = []
    for name in package:
        if name.endswith(".py"):
            bad += [f"{name}:{line} {mod}" for line, mod in forbidden_imports((root / name).read_text(), name)]
    require(not bad, "another serving engine is imported in the package: " + ", ".join(bad[:10]))
    imported = sorted(set(package) | {"merlin/__init__.py", "merlin/serving/__init__.py"})  # what the service imports
    rows = [(n, hashlib.sha256((root / n).read_bytes()).hexdigest()) for n in imported]
    return dict(package=PACKAGE, package_files=len(package), merlin_files=len(tree),
                package_sha256=hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest())
