"""Pin this shared evaluator into the tasks that run it.

vibesys-cli versions a task by the files in its own directory only. Each task that runs this evaluator therefore keeps
`evaluator.lock` (the sha256 of every file here) next to its `run.py`, and run.py refuses to start the evaluator when
this directory differs from the lock. An edit here then needs `python lock.py`, which rewrites every task's lock and so
gives every such task a new version: results measured with different evaluator code are never compared.

    python .vibesys/evaluators/glm5-flash/lock.py           # rewrite the locks of every task whose run.py uses it
    python .vibesys/evaluators/glm5-flash/lock.py --check   # exit 1 if any lock is stale
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = HERE.parents[1] / "tasks"
NAME = HERE.relative_to(HERE.parents[2]).as_posix()   # .vibesys/evaluators/glm5-flash


def files(root: Path) -> dict:
    """{relative path: sha256} of every file under root; refuses symbolic links (code from outside the commit)."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for d in dirnames:
            if (Path(dirpath) / d).is_symlink():
                raise SystemExit(f"symbolic link in the evaluator: {Path(dirpath) / d}")
        for f in sorted(filenames):
            p = Path(dirpath) / f
            if p.suffix == ".pyc":
                continue
            if p.is_symlink() or not p.is_file():
                raise SystemExit(f"not a regular file in the evaluator: {p}")
            out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(sorted(out.items()))


def users():
    return sorted(p.parent for p in TASKS.glob("*/run.py") if NAME in p.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    lock = json.dumps(dict(evaluator=NAME, files=files(HERE)), indent=1) + "\n"
    stale = []
    for task in users():
        p = task / "evaluator.lock"
        if not p.is_file() or p.read_text() != lock:
            stale.append(task.name)
            if not args.check:
                p.write_text(lock)
    verb = "stale" if args.check else "rewritten"
    print(f"{len(users())} tasks use {NAME}; {verb}: {stale or 'none'}")
    sys.exit(1 if args.check and stale else 0)


if __name__ == "__main__":
    main()
