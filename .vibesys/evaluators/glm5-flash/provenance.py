"""Evidence identity of one evaluation: the evaluated commit, the task directory, the shared evaluator and the sources.

`identity()` is taken before and after a stage; the stage fails if any of it changed while it ran.
"""
import hashlib
import json
import subprocess


def tree_digest(root):
    rows = []
    for p in sorted(root.rglob('*')):
        if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts and p.suffix != '.pyc':
            rows.append((p.relative_to(root).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()))
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()


def identity(task, evaluator, root):
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    paths = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode().split('\0')
    files = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths
             if name and (root / name).is_file() and not (root / name).is_symlink()}
    return dict(evaluated_revision=revision, task_digest=tree_digest(task), evaluator_digest=tree_digest(evaluator),
                source_digest=hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
                source_sha256=files)
