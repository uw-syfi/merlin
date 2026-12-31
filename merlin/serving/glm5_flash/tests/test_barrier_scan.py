"""glm-agentx-uc-c64 plan 14 (after j25): bench/barrier_scan.py's rule on synthetic two-core programs."""

import json
import shutil
import subprocess
import sys

import pytest

from merlin.serving.glm5_flash.bench import barrier_scan as BS


def _bir(*ins, shared=("t_set",)):
    ref = lambda ts: [{"memsetref": t} for t in ts]  # noqa: E731
    return {"functions": [{"allocations": [
        *({"Skind": "memory_location_set", "name": t, "addr_space": "Shared"} for t in shared),
        {"Skind": "memory_location_set", "name": "loc_set", "addr_space": "Local"}],
        "blocks": [{"name": "Block1", "instructions": [
            {"name": n, "opcode": op, "ins": ref(i), "outs": ref(o)} for n, op, i, o in ins]}]}]}


SAVE = ("I-1", "Save", ("loc_set",), ("t_set",))
BAR = ("I-9", "CoreBarrier", ("t_set",), ("t_set",))
CC = ("I-8", "CollectiveCompute", ("u_set",), ("u_set",))
LOAD = ("I-2", "Load", ("t_set",), ("loc_set",))
NKI = ("I-3", "NKIKLIRKernel", ("t_set",), ())
KIO = ("I-3", "NKIKLIRKernel", ("t_set",), ("t_set",))


def _scan(c0, c1):
    return BS.scan_programs([BS.program(_bir(*c0)), BS.program(_bir(*c1))])


@pytest.mark.parametrize("c0,c1,reads,bad", [
    ((SAVE, BAR, LOAD), (BAR, LOAD), 1, 0),  # k 3's order
    ((BAR, SAVE, LOAD), (BAR, LOAD), 1, 1),  # j25's k 2: the barrier before the write
    ((SAVE, BAR), (LOAD, BAR), 1, 1),  # the reader does not wait
    ((SAVE,), (LOAD,), 1, 1),
    ((SAVE, BAR), (LOAD,), 1, 1),  # a barrier on one core only
    ((SAVE, CC), (CC, LOAD, NKI), 2, 0),  # a collective syncs the cores
    ((BAR, SAVE, CC), (BAR, LOAD, CC, NKI), 2, 1),  # only the read before the collective races
    ((SAVE, LOAD), (BAR,), 0, 0),  # no cross-core read
    ((BAR, SAVE), (LOAD, BAR), 1, 0),  # read, barrier, overwrite
    ((SAVE, BAR, SAVE), (BAR, LOAD), 2, 1),  # the second write races, whatever the first one's barrier
    ((KIO,), (KIO,), 2, 0),  # one kernel's in / out tensor: its own barriers
])
def test_rule_both_ways(c0, c1, reads, bad):
    for a, b, w in ((c0, c1, 0), (c1, c0, 1)):
        n, lines = _scan(a, b)
        assert (n, len(lines)) == (reads, bad)
        assert all(ln.startswith(f"t_set: core {w} writes") for ln in lines)


def _acc(ap, addrs, shape):
    """An operand on t_set: addrs per dimension (constant, {loop axis: coefficient})."""
    return {"memsetref": "t_set", "kind": "symbolic_ap", "ap": ap, "access_shape": shape, "addrs": [
        {"kind": "AffExprKind", "c": c, "terms": [{"idx": {"kind": "AffIVKind", "axis": a}, "coeff": k}
                                                  for a, k in t.items()]} for c, t in addrs]}


def _loop(axis, ub, *ins):
    return {"name": axis + "_loop", "opcode": "Loop", "LoopAxis": {"name": axis, "lb": 0, "ub": ub, "stride": 1},
            "blocks": [{"instructions": list(ins)}]}


def _core(*ins):
    return BS.program({"functions": [{"allocations": [{"Skind": "memory_location_set", "name": "t_set",
                                                      "addr_space": "Shared", "tensor_shape": [2, 4, 8]}],
                                      "blocks": [{"name": "Block1", "instructions": list(ins)}]}]})


def _op(name, op, acc, out):
    return {"name": name, "opcode": op, "ins": [] if out else [acc], "outs": [acc] if out else []}


def test_loop_bodies_and_elements():
    """A [2, 4, 8] tensor written row by row in a loop. The reads: this core's own half (clean), the other core's, and
    one the scan cannot resolve (both reported)."""
    row = lambda c: _acc([[8, 1], [1, 8]], [(c, {}), (0, {"i": 1}), (0, {})], [2, 4, 8])  # noqa: E731
    half = lambda c: _acc([[8, 4], [1, 8]], [(c, {}), (0, {}), (0, {})], [2, 4, 8])  # noqa: E731
    save = lambda c: _loop("i", 4, _op("I-1", "Save", row(c), True))  # noqa: E731
    load = lambda acc: _loop("j", 1, _op("I-2", "Load", acc, False))  # noqa: E731
    for acc, bad in ((half(1), 0), (half(0), 1), (dict(half(1), access_shape=[64]), 1)):
        n, lines = BS.scan_programs([_core(save(0)), _core(load(acc))])
        assert (n, len(lines)) == (1, bad), lines
    runs = lambda a, axes: BS._elements(a, 64, axes).tolist()  # noqa: E731
    assert runs(row(1), {"i": (0, 4, 1)}) == [[32, 64]] and runs(row(0), {"i": (0, 4, 2)}) == [[0, 8], [16, 24]]


def test_local_tensors_are_not_shared():
    a = BS.program(_bir(("I-1", "Save", (), ("loc_set",))))
    b = BS.program(_bir(("I-2", "Load", ("loc_set",), ())))
    assert BS.scan_programs([a, b]) == (0, [])


def test_tree(tmp_path):
    for m, c0 in (("a", (SAVE, BAR)), ("b", (BAR, SAVE))):
        for nc, ins in (("nc00", c0), ("nc01", (BAR, LOAD))):
            d = tmp_path / m / "neuronxcc-x" / nc / "sg00"
            d.mkdir(parents=True)
            (d / "bir.json").write_text(json.dumps(_bir(*ins)))
    out = BS.scan_tree(tmp_path)
    assert [(x["reads"], len(x["bad"])) for x in out] == [(1, 0), (1, 1)] and out[1]["bad"][0].startswith("sg00 t_set")
    assert not list(tmp_path.rglob("neuronxcc-*"))


def test_keep_dir_keeps_only_the_compilers(tmp_path):
    code = ("import tempfile, os\n"
            "with tempfile.TemporaryDirectory(prefix='neuronxcc-') as a: pass\n"
            "with tempfile.TemporaryDirectory(prefix='other-') as b: pass\n"
            "print(os.path.isdir(a), os.path.isdir(b), a)")
    env = {"PYTHONPATH": BS.keep_dir(tmp_path / "site"), "TMPDIR": str(tmp_path), "PATH": "/usr/bin:/bin"}
    a, b, path = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True,
                                cwd=tmp_path).stdout.split()
    assert (a, b) == ("True", "False")
    shutil.rmtree(path)
