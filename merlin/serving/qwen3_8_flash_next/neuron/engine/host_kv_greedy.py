"""Greedy output after a host-tier restore equals the output without the tier, on device (one replica's ranks).

    python -m merlin.serving.qwen3_8_flash_next.neuron.engine.host_kv_greedy --profile AGENTX_2CHIP --layers 8

Per prompt (seeded random ids, --prompts lengths), on every rank in lockstep (SPMD, DP group 0):
  A  cold: prefill [0, S) in chunks, snapshot the state at S (S = the largest multiple of 32 below the prompt
     length, as the scheduler's main snapshot), prefill [S, P), decode --new tokens greedily;
  B  device prefix hit: a new request on A's blocks [0, S) and snapshot (the prefix cache's restore), prefill
     [S, P), decode;
  C  host tier: spill A's path [0, S) and the snapshot to the host (`Engine.host_spill`), free every device block
     and the snapshot, overwrite the freed blocks with an unrelated prompt, restore from the host into fresh blocks
     (`Engine.new_request_host`), prefill [S, P), decode.
Pass: A, B and C emit the same ids (bitwise: same chunk boundaries, bit-exact restores). Rank 0 writes
DIR/host_kv_greedy.json; exits non-zero on any difference. --model-dir (default the profile's) and --layers (the
first N layers, sliced engine) bound the cost; the host tier region self-test runs first (`Engine.warm_host`).
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[5]


def rank_main(rank: int, world: int, a) -> None:
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    from .config import EngineConfig
    from .engine import Engine
    from .launch import barrier, logger
    from .state import BLOCK

    log = logger(rank)
    faulthandler.dump_traceback_later(a.stall_s, exit=True)
    profile = PROFILES[a.profile]
    kw = dict(profile.engine_kwargs(), host_kv_bytes=int(a.host_gib * 2 ** 30))
    if a.model_dir:
        kw["model_dir"] = a.model_dir
    if a.layers:
        kw["layers"] = tuple(range(a.layers))
    ecfg = EngineConfig(**kw)
    eng = Engine(ecfg, rank, world, log=log)
    eng.warm_copy()
    eng.warm_host()
    for g in range(eng.n_groups):
        eng.release(eng.new_request(group=g, rid=-1 - g))
    barrier()
    chunk = max(ecfg.prefill_buckets)
    rng = random.Random(a.seed)
    results, ok = [], True
    rid = 0

    def prefill(r, toks, nxt=None):
        """toks in chunks from the request's depth (the scheduler's cuts); nxt: the prompt token after toks, None
        when toks ends the prompt (the last chunk then samples)."""
        out = None
        for s in range(0, len(toks), chunk):
            part = toks[s:s + chunk]
            fol = toks[s + chunk] if s + chunk < len(toks) else nxt
            out = eng.prefill_step([(r, part)] + [None] * (eng.n_groups - 1), follow=[fol] + [None] * (
                eng.n_groups - 1))[0][0]
        return out

    def decode(r, first):
        out = [first]
        while len(out) < a.new:
            r.next_tok = out[-1]
            res = eng.decode_step([[r]] + [[] for _ in range(eng.n_groups - 1)])
            out.extend(res[0][0])
        return out[:a.new]

    for P in a.prompts:
        t0 = time.time()
        prompt = [rng.randrange(1000, 150000) for _ in range(P)]
        S = BLOCK * ((P - 1) // BLOCK)
        # A: cold, cut at S, snapshot there
        rid += 1
        ra = eng.new_request(group=0, rid=rid)
        prefill(ra, prompt[:S], prompt[S])
        h = eng.snapshot(ra)
        ngram_ctx = list(prompt[:S])
        entry = SimpleNamespace(depth=S, blocks=list(ra.blocks[:S // BLOCK]), slot=h, ngram_ctx=ngram_ctx)
        out_a = decode(ra, prefill(ra, prompt[S:]))
        # B: the device prefix cache's restore
        rid += 1
        rb = eng.new_request(group=0, rid=rid, prefix=entry)
        out_b = decode(rb, prefill(rb, prompt[S:]))
        eng.release(rb)
        # C: spill to the host, free and overwrite the device copy, restore from the host
        hbs = list(range(10_000_000 * rid, 10_000_000 * rid + S // BLOCK))
        hs = rid
        eng.host_spill(0, list(zip(entry.blocks, hbs)), (h, hs))
        eng.release(ra)
        eng.free_slot(0, h)
        rid += 1
        junk = eng.new_request(group=0, rid=rid)
        prefill(junk, [rng.randrange(1000, 150000) for _ in range(P)])
        eng.release(junk)
        rid += 1
        rc = eng.new_request_host(0, rid, SimpleNamespace(depth=S, hbs=hbs, hs=hs, ngram_ctx=ngram_ctx))
        out_c = decode(rc, prefill(rc, prompt[S:]))
        eng.release(rc)
        eng.host_free(0, hbs, [hs])
        same = out_a == out_b == out_c
        ok &= same
        div = next((i for i in range(a.new) if not (out_a[i] == out_b[i] == out_c[i])), None)
        results.append(dict(prompt_len=P, snapshot_depth=S, new=a.new, equal=same, first_difference=div,
                            ids_cold=out_a, ids_device_hit=out_b, ids_host_restore=out_c,
                            seconds=round(time.time() - t0, 1)))
        log(f"P={P} S={S}: cold == device hit == host restore: {same} (first difference {div})")
        barrier()
    faulthandler.cancel_dump_traceback_later()
    if rank == 0:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        rec = dict(ok=ok, profile=a.profile, layers=a.layers, model_dir=ecfg.model_dir, host_gib=a.host_gib,
                   host_layout=eng.host_layout(), host_stats=eng.host.stats, results=results)
        (out / "host_kv_greedy.json").write_text(json.dumps(rec, indent=1) + "\n")
    barrier()
    if not ok:
        raise SystemExit(f"rank {rank}: greedy output after a host restore differs")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--profile", default="AGENTX_2CHIP")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--layers", type=int, default=8, help="first N layers (0 = all)")
    ap.add_argument("--prompts", default="3000,9000")
    ap.add_argument("--new", type=int, default=24)
    ap.add_argument("--host-gib", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--stall-s", type=float, default=10800.0, help="whole-run bound (cold compiles of the slice)")
    ap.add_argument("--cores", default=os.environ.get("NEURON_RT_VISIBLE_CORES", "0-7"))
    ap.add_argument("--out", default=os.path.join(os.environ.get("VIBESYS_ARTIFACTS_DIR", "."), "host_kv_greedy"))
    a = ap.parse_args(argv)
    a.prompts = [int(x) for x in a.prompts.split(",")]
    a.out = os.path.abspath(a.out)
    from .host_kv_probe import _cores, _free_port
    from .launch import spawn

    cores = _cores(a.cores)
    os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{20000 + 125 * cores[0]}"
    os.environ["PYTHONPATH"] = os.pathsep.join([str(REPO)] + [p for p in os.environ.get("PYTHONPATH", "").split(
        os.pathsep) if p])
    sys.path.insert(0, str(REPO))
    os.chdir(tempfile.mkdtemp(prefix="host_kv_greedy_"))
    return spawn(rank_main, cores[:8], _free_port(), a)


if __name__ == "__main__":
    sys.exit(main())
