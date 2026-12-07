#!/usr/bin/env python3
"""Enforce Merlin's package isolation boundaries via static AST inspection.

Rules:
  1. Shared packages (`merlin.api`, `merlin.bench`, `merlin.runtime`, `merlin.sim`) may NEVER import
     from `merlin.serving.*` or `merlin.training.*`.
  2. Every project under `merlin/serving/<P>` or `merlin/training/<P>` may import from
     `merlin.{api,bench,runtime,sim}` and its own subtree, NEVER from a sibling project.

Usage:
  python3 scripts/check_boundaries.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MERLIN_DIR = ROOT / "merlin"
SHARED_PKGS = {"api", "bench", "runtime", "sim"}
DOMAIN_PKGS = {"serving", "training"}


def _owner_of(path: Path) -> tuple[str, str | None]:
    rel = path.relative_to(MERLIN_DIR)
    parts = rel.parts
    if not parts:
        return ("root", None)
    top = parts[0]
    if top in SHARED_PKGS:
        return ("shared", top)
    if top in DOMAIN_PKGS and len(parts) >= 2 and not parts[1].endswith(".py"):
        return (top, parts[1])
    return ("root", None)


def _iter_imports(tree: ast.AST) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module))
    return found


def _check_import(owner: tuple[str, str | None], target: str) -> str | None:
    if not target.startswith("merlin."):
        return None
    parts = target.split(".")
    if len(parts) < 2:
        return None
    target_top = parts[1]
    owner_kind, owner_name = owner

    if owner_kind == "shared":
        if target_top in DOMAIN_PKGS:
            return f"shared package `merlin.{owner_name}` must not import `{target}`"
        return None

    if owner_kind in DOMAIN_PKGS and owner_name is not None:
        if target_top in SHARED_PKGS:
            return None
        if target_top in DOMAIN_PKGS:
            if len(parts) >= 3 and (target_top != owner_kind or parts[2] != owner_name):
                return (
                    f"`merlin.{owner_kind}.{owner_name}` must not import sibling `{target}` "
                    "(use `merlin.api` or copy-and-adapt locally)"
                )
    return None


def main() -> int:
    violations: list[str] = []
    for py_file in sorted(MERLIN_DIR.rglob("*.py")):
        owner = _owner_of(py_file)
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        except SyntaxError as exc:
            violations.append(f"{py_file.relative_to(ROOT)}:{exc.lineno}: SyntaxError: {exc.msg}")
            continue
        for lineno, target in _iter_imports(tree):
            err = _check_import(owner, target)
            if err:
                violations.append(f"{py_file.relative_to(ROOT)}:{lineno}: {err}")

    if violations:
        print("Import boundary violations found:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print("OK: all Merlin import boundaries are clean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
