"""Cross-core reads that no CoreBarrier orders after the write, in neuronx-cc's own output (glm-agentx-uc-c64 plan 14).

At LNC 2 a rank's program is two cores' programs. A tensor that one core writes and the other reads lives in shared HBM,
and the compiler puts a CoreBarrier between the two. j25 (the k 2 decode pool) died because the front end had emitted
that barrier BEFORE the write (core 0: barrier at instruction 200, the write at 226; core 1: barrier, the read at 265):
core 1 took its scatter indices from stale memory. The compiler reports nothing and the graph is right, so the check
reads the per-core programs the front end hands to the back end (<temp dir>/nc0{0,1}/sg*/bir.json).

Rule: every write of a Shared tensor by core w (instruction i) and every read of it by core r (j) that can touch the
same elements need a barrier b that both cores run between them, in either order: i < b on w and b < j on r (write,
then read), or j < b on r and b < i on w (read, then overwrite). A Loop's body counts at the Loop's own place, and a
barrier inside a loop is never taken as one between top-level instructions. "The same elements": each access's exact
element set over its loops' ranges; an access the scan cannot resolve counts as the whole tensor, so what it does not
understand it reports. (The first version read top-level operands only, not loop bodies, and took each tensor as one
element: it flagged the MTP fill's per-core halves.)

Not covered: barriers inside NKI kernels (one instruction here; a kernel's own in / out tensor is skipped), a
collective's own operands (it counts as a barrier: the back end syncs the two cores in front of it), two cores writing
the same elements, two names of one buffer (aliased inputs / outputs), and any reordering by the back end after
bir.json.

neuronx-cc deletes its temp directory; `keep_dir` writes a sitecustomize.py that, on PYTHONPATH, keeps them.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np

SYNC = ("CoreBarrier", "CollectiveCompute")
KERNEL = "NKIKLIRKernel"
MAX_POINTS = 1 << 25  # an access with more separate runs than this counts as the whole tensor
KEEP = '''"""Written by bench/barrier_scan.py: keep neuronx-cc's temp directories (neuronxcc-*)."""
import shutil
import tempfile

_rmtree = shutil.rmtree


def rmtree(path, *a, **k):
    if "neuronxcc-" not in str(path):
        return _rmtree(path, *a, **k)


_cleanup = tempfile.TemporaryDirectory.cleanup


def cleanup(self):
    if "neuronxcc-" not in str(self.name):
        return _cleanup(self)
    self._finalizer.detach()


shutil.rmtree = rmtree
tempfile.TemporaryDirectory.cleanup = cleanup
_inner = tempfile.TemporaryDirectory._rmtree.__func__
tempfile.TemporaryDirectory._rmtree = classmethod(
    lambda cls, name, *a, **k: None if "neuronxcc-" in str(name) else _inner(cls, name, *a, **k))
'''


def keep_dir(d: Path) -> str:
    """Write the sitecustomize into d -> d, to put first on the compiles' PYTHONPATH."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "sitecustomize.py").write_text(KEEP)
    return str(d)


def _walk(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


def _leaves(x, axes: dict):
    """The non-loop instructions of x with the ranges {axis: (lb, ub, stride)} of the loops around them."""
    if not x.get("blocks"):
        yield x, axes
        return
    ax = x.get("LoopAxis")
    if ax:
        axes = {**axes, ax["name"]: (ax["lb"], ax["ub"], ax["stride"])}
    for b in x["blocks"]:
        for y in b["instructions"]:
            yield from _leaves(y, axes)


def _elements(acc: dict, size: int, axes: dict):
    """The elements of a tensor of `size` elements that one access touches over its loops, as sorted disjoint runs
    [n, 2] (start, end); None: not resolved."""
    shape, addrs, ap = acc.get("access_shape"), acc.get("addrs"), acc.get("ap")
    if (acc.get("kind") != "symbolic_ap" or not shape or not ap or len(shape) != len(addrs or ())
            or math.prod(shape) != size):
        return None
    base, coeff, stride = 0, {}, size
    for n, e in zip(shape, addrs):
        stride //= n
        if e.get("kind") != "AffExprKind":
            return None
        base += int(e.get("c", 0)) * stride
        for t in e.get("terms", []):
            if t["idx"].get("kind") != "AffIVKind" or t["idx"]["axis"] not in axes:
                return None
            a = t["idx"]["axis"]
            coeff[a] = coeff.get(a, 0) + t["coeff"] * stride
    run, dims = 1, []
    for step, n in sorted((abs(x[0]), x[1]) for x in ap if x[1] > 1):
        if step == run and not dims:
            run *= n
        else:
            dims.append(np.arange(n, dtype=np.int64) * step)
    dims += [np.arange(*axes[a], dtype=np.int64) * c for a, c in coeff.items()]
    if math.prod(len(d) for d in dims) > MAX_POINTS:
        return None
    at = np.array([base], dtype=np.int64)
    for d in dims:
        at = (at[:, None] + d[None, :]).ravel()
    at = np.unique(at)
    cut = np.flatnonzero(np.diff(at) > run)
    return np.stack([at[np.r_[0, cut + 1]], at[np.r_[cut, len(at) - 1]] + run], 1)


def _overlap(p, q) -> bool:
    if p is None or q is None:
        return True
    i = np.searchsorted(q[:, 1], p[:, 0], side="right")
    ok = i < len(q)
    return bool((q[i[ok], 0] < p[ok, 1]).any())


class Access:
    """One operand of one instruction: its place in the program, and (computed once, when asked) its elements."""

    def __init__(self, at: int, x: dict, acc: dict, size: int, axes: dict):
        self.at, self.name, self.op, self._args = at, x["name"], x["opcode"], (acc, size, axes)

    def elements(self):
        if self._args is not None:
            self._e, self._args = _elements(*self._args), None
        return self._e


def program(bir: dict) -> tuple[dict, dict, dict]:
    """One core's bir.json -> (its barriers {name: place}, its writes and its reads of Shared tensors {tensor:
    [Access]}); place: the top-level instruction's index in program order."""
    f = bir["functions"][0]
    size = {d["name"]: math.prod(d.get("tensor_shape") or [0]) for d in _walk(f["allocations"])
            if d.get("Skind") == "memory_location_set" and d.get("addr_space") == "Shared"}
    sync, writes, reads = {}, {}, {}
    for i, x in enumerate(x for b in f["blocks"] for x in b["instructions"]):
        if x["opcode"] in SYNC:
            sync[x["name"]] = i
            continue
        for y, axes in _leaves(x, {}):
            for key, to in (("outs", writes), ("ins", reads)) if y["opcode"] not in SYNC else ():
                for acc in _walk(y.get(key, [])):
                    t = acc.get("memsetref")
                    if isinstance(t, str) and t in size:
                        to.setdefault(t, []).append(Access(i, y, acc, size[t], axes))
    return sync, writes, reads


def scan_programs(cores: list[tuple]) -> tuple[int, list[str]]:
    """Two cores' `program`s -> (cross-core write / read pairs checked, one line per pair with no barrier between)."""
    n, bad = 0, []
    for w, r in ((0, 1), (1, 0)):
        bw, br = cores[w][0], cores[r][0]
        both = [(bw[b], br[b]) for b in bw if b in br]
        writes, reads = cores[w][1], cores[r][2]
        for t in sorted(writes.keys() & reads.keys()):
            for a in writes[t]:
                for b in reads[t]:
                    n += 1
                    if a.name == b.name and a.op == b.op == KERNEL:
                        continue  # one kernel's in / out tensor
                    if any((x > a.at and y < b.at) or (x < a.at and y > b.at) for x, y in both):
                        continue
                    if _overlap(a.elements(), b.elements()):
                        bad.append(f"{t}: core {w} writes at {a.at} ({a.name} {a.op}), core {r} reads at {b.at} "
                                   f"({b.name} {b.op}), no barrier between")
    return n, bad


def scan_dir(d: Path) -> dict:
    """One neuronx-cc temp directory -> {"dir", "reads", "bad"} over its subgraphs."""
    out = dict(dir=str(d), reads=0, bad=[])
    for sg in sorted((d / "nc00").glob("sg*")):
        cores = [program(json.loads((d / nc / sg.name / "bir.json").read_text())) for nc in ("nc00", "nc01")]
        n, bad = scan_programs(cores)
        out["reads"] += n
        out["bad"] += [f"{sg.name} {b}" for b in bad]
    return out


def scan_tree(root: Path, delete: bool = True) -> list[dict]:
    """Every kept temp directory under root (one per compiled module), scanned and then deleted."""
    out = []
    for d in sorted(p for p in root.rglob("neuronxcc-*") if (p / "nc01").is_dir()):
        out.append(scan_dir(d))
        if delete:
            shutil.rmtree(d, ignore_errors=True)
    return out
