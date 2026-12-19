"""Plan 145: rank working folders through the real launch path (launch.spawn: spawn context, launch._worker, a gloo
world on 127.0.0.1), with the test's own TMPDIR. Each rank runs in a fresh, absolute temp folder inside its launch's
folder (never the repository); nothing is left in TMPDIR after a clean run, nor after a rank raises (spawn() then
terminates its peer, whose atexit hook never runs); FLASHNEXT_KEEP_RANK_DIRS=1 keeps them all.
"""

from __future__ import annotations

import json
import os
import socket
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.engine import launch

REPO = Path(__file__).resolve().parents[5]
LOG = "compile log stand-in\n"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fake_main(rank: int, world: int, args) -> None:
    """A rank (module level: the spawn child imports it). Reports its working folder and what was in it to args.out,
    leaves a compile-log stand-in there (a relative path, as neuronx-cc does), then by args.mode: "ok" returns;
    "raise": rank args.bad raises once every rank has reported, the others wait to be terminated."""
    cwd = os.getcwd()
    row = dict(rank=rank, world=world, cwd=cwd, entries=sorted(os.listdir(cwd)), pid=os.getpid())
    with open("log-neuron-cc.txt", "w") as f:
        f.write(LOG)
    Path(args.out, f"r{rank}.json").write_text(json.dumps(row))
    if args.mode == "ok":
        return
    if rank != args.bad:
        time.sleep(300)  # spawn() terminates it: SIGTERM, no atexit; its folder goes with the launch's folder
        return
    t0 = time.time()
    while len(list(Path(args.out).glob("r*.json"))) < world and time.time() - t0 < 60:
        time.sleep(0.05)
    raise RuntimeError("rank failure (test)")


@pytest.fixture
def env(tmp_path, monkeypatch):
    """(TMPDIR, out): the test's own TMPDIR (the spawn children inherit the environment; this process's tempfile
    cache is reset), one gloo thread per rank."""
    tmp, out = tmp_path / "tmp", tmp_path / "out"
    tmp.mkdir()
    out.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setenv("FLASHNEXT_RANK_THREADS", "1")
    monkeypatch.delenv(launch.KEEP_RANK_DIRS_ENV, raising=False)
    return tmp, out


def _spawn(out: Path, mode: str, world: int = 2, bad: int | None = None):
    rc = launch.spawn(fake_main, list(range(world)), _free_port(), SimpleNamespace(out=str(out), mode=mode, bad=bad))
    rows = {r: json.loads((out / f"r{r}.json").read_text()) for r in range(world)}
    return rc, rows


def _check_layout(rows: dict, tmp: Path):
    """One fresh absolute folder per rank (qfn_r<rank>_*), all inside one launch folder (qfn_spawn_*) right under
    TMPDIR, none in the repository. Returns (launch folder, rank folders)."""
    cwds = [rows[r]["cwd"] for r in sorted(rows)]
    assert len(set(cwds)) == len(cwds), cwds
    roots = {os.path.dirname(c) for c in cwds}
    assert len(roots) == 1, cwds
    root = roots.pop()
    assert os.path.realpath(os.path.dirname(root)) == os.path.realpath(tmp), root
    assert os.path.basename(root).startswith("qfn_spawn_"), root
    for r, c in zip(sorted(rows), cwds):
        assert os.path.isabs(c) and os.path.basename(c).startswith(f"qfn_r{r}_"), c
        assert rows[r]["entries"] == [], rows[r]  # fresh
        assert not Path(os.path.realpath(c)).is_relative_to(REPO.resolve()), c
    return root, cwds


def test_spawn_success_leaves_no_rank_folders(env):
    tmp, out = env
    rc, rows = _spawn(out, "ok")
    assert rc == 0
    _check_layout(rows, tmp)
    assert os.listdir(tmp) == []  # no qfn_r* folder, no launch folder


def test_spawn_with_a_raising_rank_leaves_no_rank_folders(env):
    tmp, out = env
    rc, rows = _spawn(out, "raise", bad=1)
    assert rc != 0
    _check_layout(rows, tmp)
    assert os.listdir(tmp) == []  # the raising rank's atexit, and the launch folder for the terminated one


def test_who_removes_which_folder(env, monkeypatch):
    """With spawn()'s own removal of the launch folder disabled: ranks that return or raise remove their folders at
    exit (atexit); only the terminated rank's folder (SIGTERM: no atexit) is left for the launch folder's removal."""
    tmp, out = env
    roots = []
    monkeypatch.setattr(launch, "remove_work_root", roots.append)
    rc, rows = _spawn(out, "ok")
    assert rc == 0
    root, _ = _check_layout(rows, tmp)
    assert roots == [root] and os.listdir(root) == []
    for f in out.iterdir():
        f.unlink()
    rc, rows = _spawn(out, "raise", bad=1)
    assert rc != 0
    root, cwds = _check_layout(rows, tmp)
    assert roots[1:] == [root] and os.listdir(root) == [os.path.basename(cwds[0])]  # rank 0: terminated
    assert (Path(cwds[0]) / "log-neuron-cc.txt").read_text() == LOG


def test_keep_flag_keeps_the_rank_folders(env, monkeypatch):
    tmp, out = env
    monkeypatch.setenv(launch.KEEP_RANK_DIRS_ENV, "1")
    rc, rows = _spawn(out, "ok")
    assert rc == 0
    root, cwds = _check_layout(rows, tmp)
    assert os.listdir(tmp) == [os.path.basename(root)]
    assert all((Path(c) / "log-neuron-cc.txt").read_text() == LOG for c in cwds)


def test_rank_dir_without_a_launch_folder(tmp_path, monkeypatch):
    """A direct _worker caller without a launch folder: the rank's folder is made under TMPDIR and its atexit hook
    removes it, moving a working directory inside it to the parent first; the hook does nothing in another process
    (a fork inherits it); FLASHNEXT_KEEP_RANK_DIRS=1 registers none and remove_work_root keeps the folder."""
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.delenv(launch.KEEP_RANK_DIRS_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    hooks = []
    monkeypatch.setattr(launch.atexit, "register", lambda fn, *a: hooks.append((fn, a)))
    d = launch.rank_dir(3)
    assert os.path.dirname(d) == str(tmp_path) and os.path.basename(d).startswith("qfn_r3_") and not os.listdir(d)
    [(fn, (d_hook, pid))] = hooks
    assert d_hook == d and pid == os.getpid()
    os.makedirs(os.path.join(d, "sub"))
    os.chdir(os.path.join(d, "sub"))
    Path(d, "log-neuron-cc.txt").write_text(LOG)
    fn(d, pid + 1)
    assert os.path.isdir(d) and os.getcwd() == os.path.join(d, "sub")
    fn(d, pid)
    assert not os.path.exists(d) and os.getcwd() == str(tmp_path)

    monkeypatch.setenv(launch.KEEP_RANK_DIRS_ENV, "1")
    kept = launch.rank_dir(0)
    assert len(hooks) == 1 and os.path.isdir(kept)
    launch.remove_work_root(kept)
    assert os.path.isdir(kept)
