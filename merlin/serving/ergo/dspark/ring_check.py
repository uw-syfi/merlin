"""One-core device check of the order between C1's queued ring regions and its eager ring writes (dspark/switch.py), on
rings of the served shapes, with the drafter's own methods. No checkpoint. One core has no DP groups, so the broadcast's
all-gather is a stand-in inside the graph: group g's ring is this ring plus g, and a broadcast from g adds g.

  launch, launch     eight broadcasts in a row: each reads what the one before it wrote
  write, launch      an eager write, then a broadcast at once: it reads the written ring
  launch, reset      a broadcast, then `reset` at once: the positions stay EMPTY
  launch, hand over  a broadcast, then `_to_batched` at once: EMPTY in a group that does not own the request, kept in
                     the group that does

The same "launch, reset" case without `_write`'s wait is reported as `overtaken` (entries the queued region wrote after
the clear, or lost); it does not decide the result.

    python -m merlin.serving.ergo.dspark.ring_check --out DIR
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import socket
import sys
import time
from types import SimpleNamespace

GROUPS = 4


def fake_gather(t, name):
    import torch
    return torch.cat([t + g for g in range(GROUPS)])


def make_ring(dev, window: int, layers: int, cls=None):
    """A SwitchDrafter with rings and the broadcast only (no weights)."""
    import torch

    from .drafter import EMPTY
    from .switch import SwitchDrafter, ring_bcast_body
    o = object.__new__(cls or SwitchDrafter)
    T, D = window + 128, 128
    o.ops = SimpleNamespace(dev=dev, g=0, coll=SimpleNamespace(ag=fake_gather),
                            _timed=lambda name, fn, *a, **k: fn(*a, **k))
    o.dpn, o.pg, o.max_track, o.RS, o.ring, o.stats = GROUPS, 1, GROUPS, T, T - 1, {}
    o.RK = [torch.zeros(1, D, T, dtype=torch.bfloat16, device=dev) for _ in range(layers)]
    o.RV = [torch.zeros(T, 1, D, dtype=torch.bfloat16, device=dev) for _ in range(layers)]
    o.RP = torch.full((T,), EMPTY, dtype=torch.long, device=dev)
    o.r_bcast = ring_bcast_body
    if dev.type != "cpu":
        from libtorch_neuronx_lite.compile.native_backend import register
        o.r_bcast = torch.compile(ring_bcast_body, backend=register(), fullgraph=True, dynamic=False)
    o.reset()
    return o


def run(o, reps: int, log=print, alive=lambda: None) -> dict:
    """-> {"ok", "errors", "overtaken", "rep_ms"}; o: make_ring's."""
    import torch

    from .drafter import EMPTY, ring_write
    from .switch import ring_errors
    L, T = len(o.RK), o.RP.numel()
    pos = torch.arange(T) + 5
    base = [[(torch.arange(t.numel()) % 97 + j + 1).to(t.dtype).view(t.shape) for t in KV]
            for j, KV in enumerate(zip(o.RK, o.RV))]
    empty = torch.full_like(pos, EMPTY)

    def fill():
        o._write(o.RP, pos)
        for KV, X in zip(zip(o.RK, o.RV), base):
            for t, x in zip(KV, X):
                o._write(t, x)

    def rings(add, p):  # RP goes with every layer's call: it gains add * L per broadcast
        return ring_errors(o, p, lambda j: [x + add for x in base[j]])

    def positions(p):
        got = o.RP.cpu()
        bad = (got != p).nonzero()[:, 0]
        return [] if not len(bad) else [dict(tensor="RP", wrong=len(bad), of=T, first=int(bad[0]),
                                             expected=int(p[bad[0]]), found=int(got[bad[0]]))]
    errors, over, ms = [], [], []

    def case(rep, name, bad):
        errors.extend(dict(rep=rep, case=name, **e) for e in bad)

    for rep in range(reps):
        alive()
        t = time.perf_counter()
        fill()
        for _ in range(8):
            o._bcast(2)
        case(rep, "launch, launch", rings(16, pos + 16 * L))
        fill()
        o._bcast(3)
        case(rep, "write, launch", rings(3, pos + 3 * L))
        fill()
        for _ in range(4):
            o._bcast(1)
        o.reset()
        case(rep, "launch, reset", positions(empty))
        for owner in (1, 0):  # this rank is group 0
            fill()
            for _ in range(4):
                o._bcast(1)
            o.ring_rid, o.lone_slot = 7, owner
            o._to_batched()
            case(rep, f"launch, hand over ({'owner' if owner == 0 else 'other'})",
                 positions(empty if owner else pos + 4 * L))
            assert o.slot_of == {7: owner} and o.ring_rid is None
            o.reset()
        fill()
        for _ in range(4):
            o._bcast(1)
        ring_write(o.RP, empty)
        over.append(int((o.RP.cpu() != EMPTY).sum()))
        o._wait_rings()
        o.reset()
        ms.append(round(1e3 * (time.perf_counter() - t), 1))
        if rep == 0 or errors:
            log(f"rep {rep}: {ms[-1]} ms, errors {errors[:4]}, not cleared without the wait: {over[-1]} of {T}")
        if len(errors) > 20:
            break
    return dict(ok=not errors, errors=errors[:50], overtaken=over, rep_ms=ms, window=T - 128, layers=L)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--window", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--stall", type=int, default=600, help="seconds one repetition may take (the first compiles)")
    ap.add_argument("--device", default="neuron:0")
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/ring_check"))
    args = ap.parse_args(argv)

    def alive():
        faulthandler.dump_traceback_later(args.stall, exit=True)
    alive()
    if args.device != "cpu":
        vis = os.environ.get("NEURON_RT_VISIBLE_CORES", "").split(",")[0].split("-")[0].strip()
        os.environ.update(NEURON_RT_NUM_CORES="1", NEURON_RT_VISIBLE_CORES=vis or "0")
        os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "600")
        if not os.environ.get("NEURON_RT_ROOT_COMM_ID"):
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{s.getsockname()[1]}"
        import torch.distributed as dist
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
        import libtorch_neuronx_lite  # noqa: F401

        from merlin.serving.ergo.neuron.engine.warmup import pin_compiler_env
        pin_compiler_env()
    import torch
    torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    dev = torch.device(args.device)
    if dev.type != "cpu":
        torch.zeros(1, device=dev).cpu()
    res = run(make_ring(dev, args.window, args.layers), args.reps, log=lambda *a: print(*a, flush=True), alive=alive)
    faulthandler.cancel_dump_traceback_later()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "ring_check.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("RING CHECK", "PASS" if res["ok"] else "FAIL", json.dumps(dict(res, rep_ms=res["rep_ms"][:3])), flush=True)
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
