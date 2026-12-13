"""Pin this shared evaluator into the tasks that run it.

vibesys-cli versions a task by the files in its own directory only. Each task that runs this evaluator therefore keeps
`evaluator.lock` (the sha256 of every file here) next to its `run.py`, and run.py refuses to start the evaluator when
this directory differs from the lock. An edit here then needs `python lock.py`, which rewrites every task's lock and so
gives every such task a new version: results measured with different evaluator code are never compared. (A copy of the
GLM-5.3-Flash evaluator's lock.py; users() reads each task's evaluator.lock instead of grepping its run.py.)

    python .vibesys/evaluators/qwen-flash-next/lock.py           # rewrite the locks of every task whose run.py uses it
    python .vibesys/evaluators/qwen-flash-next/lock.py --check   # exit 1 if any lock is stale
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
NAME = HERE.relative_to(HERE.parents[2]).as_posix()   # .vibesys/evaluators/qwen-flash-next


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
    """Tasks that run this evaluator: a run.py beside an evaluator.lock that names it (or, before the first lock, a
    run.py that names it). The lock's own "evaluator" field decides, so another evaluator's tasks are never claimed."""
    out = []
    for run in TASKS.glob("*/run.py"):
        lock = run.parent / "evaluator.lock"
        if lock.is_file():
            if json.loads(lock.read_text()).get("evaluator") == NAME:
                out.append(run.parent)
        elif NAME in run.read_text():
            out.append(run.parent)
    return sorted(out)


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
