"""Launcher of qwen-agentx-pd16's evaluator: evaluator/pd16_evaluate.py in this directory, on top of the shared
Qwen3.8-Flash-Next AgentX evaluator in .vibesys/evaluators/qwen-flash-next/.

vibesys-cli versions a task by the files in its own directory, so this directory pins the shared evaluator in
`evaluator.lock` (the sha256 of every file under it, the same lock as qwen-agentx-2chip's). This launcher refuses to
run unless the shared directory matches the lock exactly (no file added, removed or changed). This task's own
evaluator modules (evaluator/pd16_*.py) live in the task directory, so they are part of its version directly.

    python .vibesys/tasks/qwen-agentx-pd16/run.py <check | measure | static> [--vs-output PATH]

The evaluator runs from the checkout's root; this task's `task.json` and `pd16.json` hold the contract.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

TASK = Path(__file__).resolve().parent
ROOT = TASK.parents[2]


def files(root):
    out = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for d in dirnames:
            if (Path(dirpath) / d).is_symlink():
                sys.exit(f"symbolic link in the evaluator: {Path(dirpath) / d}")
        for f in sorted(filenames):
            p = Path(dirpath) / f
            if p.suffix == ".pyc":
                continue
            if p.is_symlink() or not p.is_file():
                sys.exit(f"not a regular file in the evaluator: {p}")
            out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(sorted(out.items()))


def main():
    lock = json.loads((TASK / "evaluator.lock").read_text())
    evaluator = ROOT / lock["evaluator"]
    have = files(evaluator)
    if have != lock["files"]:
        changed = sorted(k for k in set(have) | set(lock["files"]) if have.get(k) != lock["files"].get(k))
        sys.exit(f"{lock['evaluator']} differs from {TASK.name}/evaluator.lock in {changed[:10]}: "
                 "the shared evaluator is part of this task; edit it only with a new lock (lock.py)")
    own = TASK / "evaluator"
    for p in own.rglob("*"):
        if p.is_symlink() or not (p.is_file() or p.is_dir()):
            sys.exit(f"not a regular file in the task's evaluator: {p}")
    os.chdir(ROOT)
    argv = [sys.executable, "-B", str(own / "pd16_evaluate.py"), *sys.argv[1:2], "--task-dir", str(TASK),
            *sys.argv[2:]]
    os.execv(sys.executable, argv)


if __name__ == "__main__":
    main()
