"""The precision rules a program can check (OBJECTIVE.md "Precision"), before a check or a measure launches anything:

- sum reductions between chips: `Coll.ar` and `Coll.rs` (neuron/engine/neuron_ops.py) are the only ones in the engine, and
  each refuses an operand that is not fp32, so a BF16 reduction cannot be traced into a graph;
- expert weights: `neuron/ops/moe_device.py` `ep_layer_weights`, which every expert passes on its way to the device, takes
  a 6-bit (E4M1) copy only when nothing in it was rounded: it raises on a tensor that E4M1 cannot hold, packed at load or
  before (or keeps that tensor in FP8), and still accepts an exact one.

Two more run on the live service: evaluate.py's audit of the drafter's attention window (`audit_drafters`) and
weights.py's audit of the model files it opens (only the pinned shards, whose every expert weight equals the native MXFP4
value). What no program here sees, a
BF16 sum inside a rank or a rounding of weights elsewhere, is judged on the diff.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

PACKAGE = "merlin/serving/ergo/"
COLL = PACKAGE + "neuron/engine/neuron_ops.py"
SUMS = {"all_reduce", "all_reduce_coalesced", "reduce", "reduce_scatter", "reduce_scatter_tensor",
        "reduce_scatter_tensor_coalesced"}
PROBE = """
import json, torch
from merlin.serving.ergo.neuron.engine.neuron_ops import Coll
out = {}
coll = Coll({"world": None}, cpu=True)
for name in ("ar", "rs"):
    for kind in ("float32", "bfloat16", "float16"):
        try:
            getattr(coll, name)(torch.ones(4, 4, dtype=getattr(torch, kind)), "world")
            out[name + " " + kind] = "accepted"
        except (TypeError, ValueError, AssertionError) as exc:
            out[name + " " + kind] = "refused"
try:
    from merlin.serving.ergo.neuron.ops import moe_device as D, moe_e4m1 as E
except ImportError:
    E = None
if E is not None:
    H, I = 2048, 4096
    one = lambda n: torch.ones(1, n)
    good = torch.full((1, I, H), 1.5).to(torch.float8_e4m3fn)
    lossy = good.clone()
    lossy.view(torch.uint8)[0, 7, 5] = 1          # the smallest FP8 subnormal: no E4M1 value
    up = good.reshape(1, H, I)
    rest = (one(H), torch.zeros(H, 256, dtype=torch.bfloat16), torch.zeros(256), [0])

    def load(down, packed=None):
        L = D.ep_layer_weights(None if packed else up, one(I), None if packed else down, one(H), *rest,
                               **(dict(e4m1_packed=packed) if packed else {}))
        return L["down"].dtype == torch.int32

    def verdict(f):
        try:
            return "accepted" if f() else "kept in fp8"
        except (TypeError, ValueError, AssertionError, RuntimeError) as exc:
            return "refused"
    E.ENABLED = False
    words = E.pack_rows(torch.full((1, H * I), 0x3C, dtype=torch.uint8))
    for rest_of in ((0, None), (0,)):             # (up, down, rounded count[, channel factors])
        out["e4m1 shard exact"] = verdict(lambda: load(None, (words, words, *rest_of)))
        if out["e4m1 shard exact"] == "accepted":
            break
    out["e4m1 shard rounded"] = verdict(lambda: load(None, (words, words, 7, *rest_of[1:])))
    E.ENABLED = True
    out["e4m1 load exact"] = verdict(lambda: load(good))
    out["e4m1 load rounded"] = verdict(lambda: load(lossy))
print("PROBE " + json.dumps(out))
"""
WANT = {"ar float32": "accepted", "ar bfloat16": "refused", "ar float16": "refused", "rs float32": "accepted",
        "rs bfloat16": "refused", "rs float16": "refused", "e4m1 shard exact": "accepted", "e4m1 shard rounded": "refused",
        "e4m1 load exact": "accepted", "e4m1 load rounded": "refused"}
KEPT = {"e4m1 load exact", "e4m1 load rounded"}  # may also stay in FP8


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def raw_sums(source, inside_coll=False):
    """[line] of every torch.distributed sum reduction in a module's text outside class Coll (allowed there when
    `inside_coll`); the host barrier `all_reduce(torch.zeros(1))` is not one."""
    tree, skip = ast.parse(source), set()
    if inside_coll:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "Coll":
                skip = {id(x) for x in ast.walk(node)}
    found = []
    for node in ast.walk(tree):
        if id(node) in skip:
            continue
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("torch.distributed"):
            found += [node.lineno for a in node.names if a.name in SUMS]
        elif isinstance(node, ast.Attribute) and node.attr in SUMS:
            base = ast.unparse(node.value).split(".")[-1]
            if base in ("fc", "dist", "distributed", "_functional_collectives"):
                found.append(node.lineno)
    barriers = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and n.args
                and ast.unparse(n.args[0]) == "torch.zeros(1)"]
    return sorted(x for x in found if x not in barriers)


def verdict(probe):
    bad = [f"{k}: {v}, must be {WANT[k]}" for k, v in probe.items()
           if v != WANT[k] and not (v == "kept in fp8" and k in KEPT)]
    missing = [k for k in WANT if k not in probe and not k.startswith("e4m1")]
    return bad + [f"{k}: not probed" for k in missing]


def audit(root: Path) -> dict:
    root = Path(root)
    bad = []
    for p in sorted((root / PACKAGE).rglob("*.py")):
        rel = p.relative_to(root).as_posix()
        if "/tests/" not in rel and "/reference/" not in rel:
            bad += [f"{rel}:{line} sums across ranks outside Coll" for line in raw_sums(p.read_text(), rel == COLL)]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ERGO_", "NEURON_RT_"))}
    run = subprocess.run([sys.executable, "-B", "-c", PROBE], cwd=root, env=dict(env, PYTHONPATH=str(root)),
                         capture_output=True, text=True, timeout=900)
    line = next((x for x in run.stdout.splitlines() if x.startswith("PROBE ")), None)
    require(run.returncode == 0 and line, f"the precision probe did not run: {run.stderr[-1500:]}")
    probe = json.loads(line[6:])
    bad += verdict(probe)
    require(not bad, "precision rules (OBJECTIVE.md \"Precision\"): " + "; ".join(bad[:12]))
    return probe
