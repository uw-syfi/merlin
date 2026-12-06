"""CPU manifest and AST integrity checks for the Trainium2 NKI megakernel."""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "megakernel"
VARIANTS = ('w8', 'w4')


def test_megakernel_files_and_syntax() -> None:
    for rel in VARIANTS:
        d = ROOT / rel if rel else ROOT
        assert (d / "submission.py").is_file(), f"Missing submission.py in {d}"
        assert (d / "case.json").is_file(), f"Missing case.json in {d}"
        assert (d / "TASK.md").is_file(), f"Missing TASK.md in {d}"
        case = json.loads((d / "case.json").read_text(encoding="utf-8"))
        assert isinstance(case, dict) and case
        sub_tree = ast.parse((d / "submission.py").read_text(encoding="utf-8"), filename=str(d / "submission.py"))
        fns = {n.name for n in ast.walk(sub_tree) if isinstance(n, ast.FunctionDef)}
        assert "build" in fns, f"{d / 'submission.py'} must define build(case)"
        py_files = sorted(d.rglob("*.py"))
        assert len(py_files) >= 2, f"Expected NKI kernel source alongside submission.py in {d}"
        for p in py_files:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
