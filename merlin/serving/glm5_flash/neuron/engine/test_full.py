"""Engine greedy correctness vs the CPU reference: different prompts per DP group, chunked prefill, decode.

Reference runs (CPU, cached as JSON):  .cpuenv/bin/python -m merlin.serving.glm5_flash.neuron.engine.test_full --make-ref --layers 0,1,2,3,4
Engine (32 ranks):
  scripts/nrun.sh --name glm-test -e NEURON_RT_ROOT_COMM_ID=127.0.0.1:61000 -- \
      python -m merlin.serving.glm5_flash.neuron.engine.test_full --cores 32-63 --layers 0,1,2,3,4 --port 29600
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

REF_DIR = Path(os.environ.get("GLM_REF_DIR", "/scratch/glm-ref"))


def prompts(n_groups: int, vocab: int, lengths):
    import random

    rnd = random.Random(1234)
    return [[rnd.randrange(1000, vocab - 1000) for _ in range(lengths[g % len(lengths)])] for g in range(n_groups)]


def ref_path(layers, lengths, new):
    tag = "all" if layers is None else "-".join(map(str, layers))
    return REF_DIR / f"ref_L{tag}_P{'-'.join(map(str, lengths))}_N{new}.json"


def make_ref(layers, lengths, new, n_groups):
    import torch

    from merlin.serving.glm5_flash.reference.model import GLMReference

    torch.set_num_threads(64)
    m = GLMReference(layers=layers)
    ps = prompts(n_groups, m.cfg.vocab_size, lengths)
    outs = [m.generate(p, new, stop_ids=()) for p in ps]
    REF_DIR.mkdir(parents=True, exist_ok=True)
    path = ref_path(layers, lengths, new)
    path.write_text(json.dumps({"layers": layers, "prompts": ps, "outputs": outs}))
    print("wrote", path)


def engine_main(rank, world, args):
    from merlin.serving.glm5_flash.neuron.engine.config import EngineConfig
    from merlin.serving.glm5_flash.neuron.engine.engine import DecodeRow, Engine, PrefillItem
    from merlin.serving.glm5_flash.neuron.engine.launch import logger

    log = logger(rank)
    if args.oracle:
        cases = [json.loads(p.read_text()) for p in sorted(Path(args.oracle).glob("*.json"))]
        ref = {"prompts": [c["prompt_ids"] for c in cases], "outputs": [c["output_ids"] for c in cases],
               "margins": [c["margins"] for c in cases], "names": [c["name"] for c in cases]}
        n = min(len(o) for o in ref["outputs"])
        ref["outputs"] = [o[:n] for o in ref["outputs"]]
    else:
        ref = json.loads(Path(args.ref).read_text())
    ecfg = EngineConfig(world=world, tp=args.tp, layers=None if args.layers is None else tuple(args.layers),
                        prefill_buckets=tuple(args.prefill_buckets), decode_buckets=tuple(args.decode_buckets))
    eng = Engine(ecfg, rank, world, log=log)
    dp = ecfg.dp
    ps = ref["prompts"][:dp]
    slots = [1 + (g % (ecfg.slots - 1)) for g in range(dp)]
    chunk = args.chunk
    first = [None] * dp
    pos = [0] * dp
    while any(pos[g] < len(ps[g]) for g in range(dp)):
        items = []
        for g in range(dp):
            if pos[g] < len(ps[g]):
                n = min(chunk, len(ps[g]) - pos[g])
                items.append(PrefillItem(slots[g], pos[g], ps[g][pos[g]:pos[g] + n]))
                pos[g] += n
            else:
                items.append(None)
        toks = eng.prefill_step(items)
        for g in range(dp):
            if items[g] is not None and pos[g] == len(ps[g]):
                first[g] = toks[g]
    outs = [[first[g]] for g in range(dp)]
    new = len(ref["outputs"][0])
    for _ in range(new - 1):
        batches = [[DecodeRow(slots[g], len(ps[g]) + len(outs[g]) - 1, outs[g][-1])] for g in range(dp)]
        res = eng.decode_step(batches)
        for g in range(dp):
            outs[g].append(res[g][0])
    if rank == 0:
        agree = []
        for g in range(dp):
            r = ref["outputs"][g]
            k = next((i for i in range(len(r)) if outs[g][i] != r[i]), len(r))
            agree.append(k)
            extra = ""
            if "margins" in ref and k < len(r):
                extra = f" ({ref['names'][g]}: ref margin at divergence {ref['margins'][g][k]:.3f}, min margin before {min(ref['margins'][g][:k] or [0]):.3f})"
            log(f"group {g}: first divergence at {k}/{len(r)}{extra}  engine {outs[g][:12]}  ref {r[:12]}")
        log("RESULT", json.dumps({"prefix_agree": agree, "n": new}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-ref", action="store_true")
    ap.add_argument("--layers", type=lambda s: [int(x) for x in s.split(",")] if s != "all" else None, default=None)
    ap.add_argument("--lengths", type=lambda s: [int(x) for x in s.split(",")], default=[37, 300, 2100, 1000])
    ap.add_argument("--new", type=int, default=16)
    ap.add_argument("--groups", type=int, default=4)
    ap.add_argument("--cores", default="32-63")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--port", type=int, default=29600)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--oracle", default=None, help="directory of make_oracle records (one prompt per DP group)")
    ap.add_argument("--prefill-buckets", type=lambda s: [int(x) for x in s.split(",")], default=[512, 2048])
    ap.add_argument("--decode-buckets", type=lambda s: [int(x) for x in s.split(",")], default=[8])
    a = ap.parse_args()
    if a.make_ref:
        make_ref(a.layers, a.lengths, a.new, a.groups)
        return
    a.ref = None if a.oracle else str(ref_path(a.layers, a.lengths, a.new))
    lo, hi = (int(x) for x in a.cores.split("-"))
    from merlin.serving.glm5_flash.neuron.engine.launch import spawn

    raise SystemExit(spawn(engine_main, list(range(lo, hi + 1)), a.port, a))


if __name__ == "__main__":
    main()
