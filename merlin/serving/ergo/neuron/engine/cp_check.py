"""Device checks of context parallelism for the global layers (engine2; layout `v1cp-c32`, cp_attn.py).

    # truncated real model (layers 0-3) with small per-stripe pools, requests longer than one stripe; then the
    # CPU reference replay (host, no device) of the same batches:
    python -m merlin.serving.ergo.neuron.engine.cp_check device --weights shards:/scratch/models/ergo/shards-v1-c32-exact:4 \
        --global-pages 48 --workload '[{"len": 15000}, {"len": 3000}, {"len": 700}]' --out $A
    python -m merlin.serving.ergo.neuron.engine.cp_check ref --run $A/run.pkl --out $A
    # full model, a needle beyond the v1-lite cap (262k tokens per DP group):
    python -m merlin.serving.ergo.neuron.engine.cp_check device --weights shards:/scratch/models/ergo/shards-v1-c32-exact \
        --global-pages 2048 --local-pages 256 --workload '[{"needle": 300000, "depth": 0.12}]' --max-tokens 24 --out $A

    # the standard fr-restart case (run it before changing a default device path; j437 / j444 / j451 caught the nki2
    # T=256 regression behind j397 / j412's fr flips, which every CPU test and the simulator passed):
    export ERGO_MOE_ONE_COPY=1 ERGO_MOE_SCRATCH_OUT=0 \
           ERGO_DECODE_ROWS=8,64,256,1024
    python -m merlin.serving.ergo.neuron.engine.cp_check device --scenario fr-restart --layout v1cpsg-c32-t --global-pages 48 \
        --local-pages 64 --options '{"pack_idx": 0, "ship_cache": 0, "reuse_aout": 0, "block": 1, "cp_fixed_pages": 2048,
        "moe_decode": "nki", "moe_prefill": "nki2", "block_prefill": 1}' --out $A      (~4 min of device)
    python -m merlin.serving.ergo.neuron.engine.cp_check ref --run $A/run.pkl --out $A   (compare.json: token agreement, hidden
        rel per step, layer_trace: per-layer attention / output rel of every prefix-hit prefill; j451 passes with
        agreement 915/950, max hidden rel 0.067, every traced layer <= 0.004; the regression showed 0.35 after layer 1)

One SPMD process per NeuronCore (64), the service scheduler on rank 0 (striped global pool, cp = 4), every StepBatch
broadcast; rank 0 records batches, tokens of every group and the final hidden states of its group's sampled rows
(run.pkl). Needle workloads: a filler document with one "secret code" line at the given depth, asked at the end
(chat template); the greedy reply must contain the code.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import socket
import sys
import time
from dataclasses import replace

NAMES = ["Amber", "Basalt", "Cobalt", "Dune", "Ember", "Fjord", "Garnet", "Harbor"]
FILLER = ["The archive lists {a} crates of {b} shipped from the northern depot in week {c}.",
          "Inspectors noted that the {b} batch stored in hall {c} matched the manifest of {a} items.",
          "A courier carried {a} sealed letters about {b} to the station on route {c}.",
          "The committee reviewed {a} reports on {b} and scheduled a follow-up for day {c}."]
GOODS = ["copper wire", "linen", "glass beads", "salt", "maps", "dyes", "lamp oil", "seeds"]


def needle_prompt(tok, n_tokens: int, depth: float, seed: int = 0):
    """-> (prompt ids, code, name): ~n_tokens of filler with 'The secret code of <name> is <code>.' at depth."""
    rnd = random.Random(seed)
    name = rnd.choice(NAMES) + "-" + str(rnd.randrange(100, 999))
    code = str(rnd.randrange(1000000, 9999999))
    line = lambda: rnd.choice(FILLER).format(a=rnd.randrange(2, 999), b=rnd.choice(GOODS), c=rnd.randrange(1, 60))  # noqa: E731
    per = len(tok.encode(" ".join(line() for _ in range(200)))) / 200  # tokens per filler line
    n_lines = int(n_tokens / per)
    lines = [line() for _ in range(n_lines)]
    lines.insert(int(depth * n_lines), f"The secret code of {name} is {code}.")
    msgs = [{"role": "user", "content": "Read the following log carefully.\n\n" + "\n".join(lines)
             + f"\n\nWhat is the secret code of {name}? Answer with the code only."}]
    ids = tok.apply_chat_template(msgs, enable_thinking=False)
    return ids, code, name


def _profile(gp, lp, chunk, max_context, host_pages=0, over=None):
    from merlin.serving.ergo.service import settings as S
    kw = dict(name="CPCHECK", global_pages=gp, local_pages=lp, max_seqs=4, prefill_chunk=chunk, max_decode_rows=8,
              max_context=max_context, host_pages=host_pages)
    return replace(S.PROFILES["STUB"], **dict(kw, **(over or {})))


FR_PROF = {"sp_prefill": False, "sp_oldest": False, "prefix_cache": True, "admit_dedup": True, "admit_hit_first": True,
           "max_seqs": 8}  # --scenario fr-restart's scheduler (C32's admission knobs, SP off)


class FrRestarts:
    """--fr: the fr gate's restart pattern (scaffold's test_fr_restarts_match_cold; j397 / j412's device fr failed on
    it): records of random prompts decode max_tokens, and each, when it finishes, restarts as prompt + its first
    cuts[k] generated tokens (prefix hits ending mid-page, start 128 for the short prompts), concurrently."""

    def __init__(self, spec: dict, vocab: int, seed: int):
        rng = random.Random(seed)
        self.lens, self.cuts = spec.get("lens", [71, 90, 60, 94]), spec.get("cuts", [34, 27, 4, 22, 3])
        mt = spec.get("max_tokens", 40)  # int, or one per record (staggered finishes: lone-group restart prefills
        self.mt = [int(x) for x in mt] if isinstance(mt, list) else [int(mt)] * len(self.lens)  # without SP prefill)
        self.recs = {i: [rng.randrange(3, vocab) for _ in range(n)] for i, n in enumerate(self.lens)}
        self.live, self.out, self.rid, self.meta = {}, {}, 0, []

    def start(self, sched) -> None:
        for i, p in self.recs.items():
            self._add(sched, i, 0, p)

    def _add(self, sched, i: int, k: int, p: list) -> None:
        sched.add(self.rid, p, self.mt[i], ignore_eos=True)
        self.live[self.rid] = (i, k, p)
        self.meta.append(dict(rid=self.rid, kind="fr", record=i, restart=k, tokens=len(p)))
        self.rid += 1

    def after(self, sched, emitted) -> None:
        for r_, tok, fin in emitted:
            self.out.setdefault(r_, []).append(tok)
            if fin and r_ in self.live:
                i, k, p = self.live.pop(r_)
                if k + 1 < len(self.cuts):
                    self._add(sched, i, k + 1, p + self.out[r_][:self.cuts[k]])


def _rank(rank: int, cores: list, port: int, args) -> None:
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "1800")
    os.environ["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
    t0 = time.time()
    log_f = open(os.path.join(args.out, f"rank{rank}.log"), "w")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        print(f"[{time.time() - t0:7.1f}s r{rank}] {msg}", flush=True, file=log_f)
        if rank == 0:
            print(f"[{time.time() - t0:7.1f}s r{rank}] {msg}", flush=True)

    import torch
    import torch.distributed as dist

    torch.set_num_threads(int(os.environ.get("ERGO_RANK_THREADS", "4")))
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=len(cores))
    import libtorch_neuronx_lite  # noqa: F401

    torch.zeros(1, device="neuron:0").cpu()  # NRT init before the weight load (j131 lesson)
    from merlin.serving.ergo.service.scheduler import Scheduler

    from .bringup import hbm
    from .layout import PRESETS
    from .model import ErgoEngine
    from .neuron_ops import NeuronOps, make_coll
    from .weights import rank_weights

    from .layout import LayoutConfig
    lay = LayoutConfig.from_json(args.layout) if args.layout.endswith(".json") else PRESETS[args.layout]
    g = lay.attn_coords(rank)[0]
    cfg, wsrc, winfo = rank_weights(args.weights, lay, rank, log=log)
    ops = NeuronOps(cfg, lay, rank, wsrc, args.global_pages, args.local_pages, make_coll(lay, rank),
                    torch.device("neuron:0"), log=log)
    if hasattr(wsrc, "release"):
        wsrc.release()
    for k, v in json.loads(args.options).items():
        ops.set_option(k, v)
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    eng.keep_hidden = rank == 0
    log(f"engine up ({winfo['kind']}, {cfg.num_hidden_layers} layers, cp {ops.cp})")
    cp = (lay.attn_dp * (2 if lay.kv_split else 1)) if lay.global_cp_over_dp else 1  # global stripes
    prof = _profile(args.global_pages - 1, args.local_pages - 1, args.chunk, args.max_context, args.host_pages,
                    json.loads(args.prof))
    work = [] if args.fr else json.loads(args.workload)
    fr = FrRestarts(json.loads(args.fr), cfg.vocab_size, args.seed) if args.fr else None
    meta = []
    sched = None
    if rank == 0:
        sched = Scheduler(prof, lay.attn_dp, cp=cp, **(dict(split_from=lay.kv_split_from // 128,
                                                           split_rep=lay.kv_split_rep_pages or None)
                                                      if lay.kv_split else {}))
        tok = None
        rng = random.Random(args.seed)
        for rid, w in enumerate(work):
            if "needle" in w:
                if tok is None:
                    from merlin.serving.ergo.config import meta_dir
                    from merlin.serving.ergo.service.tokenizer import ErgoTokenizer
                    tok = ErgoTokenizer(meta_dir())
                ids, code, name = needle_prompt(tok, w["needle"], w.get("depth", 0.5), seed=rid + args.seed)
                meta.append(dict(rid=rid, kind="needle", tokens=len(ids), code=code, name=name))
            else:
                ids = [rng.randrange(1000, cfg.vocab_size) for _ in range(w["len"])]
                meta.append(dict(rid=rid, kind="random", tokens=len(ids)))
            sched.add(rid, ids, w.get("max_tokens", args.max_tokens), ignore_eos=True)
        if fr is not None:
            fr.start(sched)
            meta = fr.meta
        log(f"workload: {json.dumps(meta)} profile {json.loads(args.prof)} host_pages {args.host_pages}")
    run = []
    t_run = time.time()
    while True:
        obj = [sched.schedule() if rank == 0 else None]
        dist.broadcast_object_list(obj, src=0)
        batch = obj[0]
        if batch is None:
            break
        trace_seq = None
        if args.trace_hits and rank == 0:  # per-layer rows of this group's prefix-hit prefills (start > 0, n > 1)
            r0 = 0
            for s_ in [x for x in batch.seqs if x.group == g]:
                if s_.start > 0 and s_.n > 1 and trace_seq is None:
                    trace_seq = (s_.rid, s_.start, s_.n)
                    ops.trace, ops.trace_rows = [], list(range(r0, r0 + s_.n))
                r0 += s_.n
        t = time.time()
        toks = eng.forward(batch)
        dt = time.time() - t
        tr = None
        if trace_seq is not None:
            tr = [(e["layer"], e["x"], e["a"]) for e in ops.trace]
            ops.trace, ops.trace_rows = None, []
        if rank == 0:
            emitted = sched.complete(batch, toks)
            if fr is not None:
                fr.after(sched, emitted)
            run.append(dict(batch=batch, toks=toks, hidden=eng.last_hidden, wall_s=dt,
                            **(dict(trace=tr, trace_seq=trace_seq) if tr is not None else {})))
            if batch.kind != "prefill" or len(run) % 20 == 0 or dt > 30:
                mem = hbm(cores[rank]) if len(run) % 20 == 0 else {}
                log(f"step {batch.step} {batch.kind} rows {batch.rows()} "
                    f"max_end {max(s.end for s in batch.seqs)} -> {toks} ({dt:.2f} s)"
                    + (f" hbm {mem.get('total', 0) / 2**30:.2f} GiB (tensors {mem.get('tensors', 0) / 2**30:.2f}, "
                       f"code {mem.get('model_code', 0) / 2**30:.2f}, scratch "
                       f"{mem.get('model_shared_scratchpad', 0) / 2**30:.2f}, rings {mem.get('dma_rings', 0) / 2**30:.2f})"
                       if mem else ""))
    if rank == 0:
        if sched.stats:
            log("scheduler stats " + json.dumps({k: v for k, v in sched.stats.items() if isinstance(v, (int, float))}))
        res = dict(meta=meta, steps=len(run), run_s=round(time.time() - t_run, 1), layout=lay.to_dict(),
                   weights=args.weights, global_pages=args.global_pages, local_pages=args.local_pages, cp=cp)
        outs = {}
        for r in run:
            for rid, t in r["toks"].items():
                outs.setdefault(rid, []).append(t)
        res["tokens"] = outs
        if any(m["kind"] == "needle" for m in meta):
            from merlin.serving.ergo.config import meta_dir
            from merlin.serving.ergo.service.tokenizer import ErgoTokenizer
            tok = ErgoTokenizer(meta_dir())
            for m in meta:
                m["text"] = tok.decode(outs.get(m["rid"], []))
                if m["kind"] == "needle":
                    m["found"] = m["code"] in m["text"]
            log("needles: " + json.dumps([{k: m.get(k) for k in ("rid", "tokens", "code", "text", "found")}
                                          for m in meta], ensure_ascii=False))
        with open(os.path.join(args.out, "result.json"), "w") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)
        with open(os.path.join(args.out, "run.pkl"), "wb") as f:
            pickle.dump(dict(res, run=run), f)
        log("done")
    dist.all_reduce(torch.zeros(1))


def device(args) -> int:
    import multiprocessing as mp

    vis = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    if "-" in vis:
        a, b = vis.split("-")
        cores = list(range(int(a), int(b) + 1))
    else:
        cores = [int(c) for c in vis.split(",") if c.strip()]
    cores = cores[:64]
    assert len(cores) == 64, vis
    os.makedirs(args.out, exist_ok=True)
    if not os.environ.get("NEURON_RT_ROOT_COMM_ID"):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{s.getsockname()[1]}"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_rank, args=(r, cores, port, args)) for r in range(len(cores))]
    for p in procs:
        p.start()
    rc = 0
    while procs:
        for p in list(procs):
            p.join(timeout=1)
            if p.exitcode is not None:
                procs.remove(p)
                rc |= p.exitcode
                if p.exitcode != 0:
                    for q in procs:
                        q.terminate()
    return rc


def sp_replay(b):
    """The reference replay of an SP prefill step (pieces of one rid in several groups): on the device every group
    writes EVERY piece's local K / V into its own local pool (the gathered [dp * Tq] rows at its own piece's ring pages,
    NeuronOps._sp_slots), which per-group RefOps cannot do. Replay instead the whole chunk in every group holding a
    piece (its ring pages, the same global pages; sampling only where the device's piece samples): each group's local
    pool then holds the chunk's K / V as on the device, and global writes repeat identical values."""
    from collections import defaultdict
    by = defaultdict(list)
    for s_ in b.seqs:
        by[s_.rid].append(s_)
    if all(len(v) == 1 for v in by.values()):
        return b
    seqs = []
    for rid, ps in by.items():
        if len(ps) == 1:
            seqs.extend(ps)
            continue
        ps = sorted(ps, key=lambda x: x.start)
        toks = [t for x in ps for t in x.tokens]
        gp = max((x.gpages for x in ps), key=len)
        for x in ps:  # (each group's piece table covers the whole step's window: scheduler._sp_pieces)
            seqs.append(replace(x, start=ps[0].start, tokens=list(toks), gpages=list(gp)))
    return replace(b, seqs=seqs)


def ref(args) -> int:
    """CPU replay of run.pkl through ErgoEngine + RefOps over the MXFP4 oracle truncated to the run's layers (global
    page ids are replica-wide under CP: one global tensor shared by the groups' pools)."""
    import torch

    from merlin.serving.ergo.reference.config import ErgoConfig
    from merlin.serving.ergo.reference.model import ErgoReference

    from .layout import LayoutConfig
    from .model import ErgoEngine, KVPools, RefOps
    from .weights import parse_spec

    R = pickle.load(open(args.run, "rb"))
    n = len(parse_spec(R["weights"])["layers"])
    cfg = replace(ErgoConfig.from_model_dir(args.ref_model), num_hidden_layers=n)
    refm = ErgoReference(args.ref_model, cfg=cfg, layers=n)
    lay = LayoutConfig.from_dict(R["layout"])
    dp, cp = lay.attn_dp, R["cp"]
    gpn = R["global_pages"] * cp
    pools = {g: KVPools(cfg, gpn, R["local_pages"], cfg.num_key_value_heads, dtype=torch.float32) for g in range(dp)}
    for g in range(1, dp):
        pools[g].g = pools[0].g
    one = LayoutConfig(name="ref1", replicas=1, attn_tp=1, attn_dp=1, moe_ep=1, dense_tp=1, lm_tp=1, cores=1)
    eng = ErgoEngine(cfg, one, RefOps(refm), pools, groups=list(range(dp)))
    eng.keep_hidden = True
    rows, agree, nt = [], 0, 0
    ops, layer_rows = eng.ops, []
    f_att, f_res = ops.attention, ops.ffn_residual
    cur = {}

    def att_(i, kind, h, step):  # per-layer probe (device --trace-hits): attention output / layer output rows
        o = f_att(i, kind, h, step)
        if cur.get("span"):
            cur.setdefault("a", {})[i] = o[cur["span"][0]:cur["span"][1]].float().clone()
        return o

    def res_(i, f, x):
        y = f_res(i, f, x)
        if cur.get("span"):
            cur.setdefault("x", {})[i] = y[cur["span"][0]:cur["span"][1]].float().clone()
        return y

    ops.attention, ops.ffn_residual = att_, res_
    for r in R["run"]:
        b = sp_replay(r["batch"])
        cur.clear()
        if r.get("trace_seq"):
            rid_, st_, n_ = r["trace_seq"]
            o_ = 0
            for s_ in b.seqs:
                if s_.rid == rid_ and s_.start == st_:
                    cur["span"] = (o_, o_ + s_.n)
                o_ += s_.n
        t = time.time()
        toks = eng.forward(b)
        if cur.get("span"):
            rel = lambda d_, c_: round(float((d_ - c_).norm() / max(c_.norm(), 1e-30)), 5)  # noqa: E731
            per = [dict(layer=L_, attn_rel=rel(a_, cur["a"][L_]), out_rel=rel(x_, cur["x"][L_]),
                        attn_rel_last=rel(a_[-1], cur["a"][L_][-1]), out_rel_last=rel(x_[-1], cur["x"][L_][-1]),
                        attn_rel_rows=[rel(a_[j], cur["a"][L_][j]) for j in range(a_.shape[0])])
                   for L_, x_, a_ in r["trace"] if L_ in cur.get("a", {})]
            layer_rows.append(dict(step=b.step, rid=r["trace_seq"][0], start=r["trace_seq"][1], n=r["trace_seq"][2],
                                   layers=per))
            print("trace step %d rid %d start %d n %d: " % (b.step, *r["trace_seq"])
                  + "; ".join("L%d attn %.4f out %.4f" % (p_["layer"], p_["attn_rel"], p_["out_rel"]) for p_ in per),
                  flush=True)
        samp = [s for s in b.seqs if s.sample]
        hr = eng.last_hidden  # every group's sampled rows, batch order
        hd = r["hidden"]  # rank 0's group (0) sampled rows
        g0 = [i for i, s in enumerate(samp) if s.group == 0]
        for i, s in enumerate(samp):
            d, c = r["toks"].get(s.rid), toks[s.rid]
            agree += d == c
            nt += 1
            row = dict(step=b.step, kind=b.kind, rid=s.rid, group=s.group, pos=s.end - 1, device=d, ref=c)
            if s.group == 0 and hd is not None and hr is not None:
                j = g0.index(i)
                row["hidden_rel_err"] = round(float((hd[j] - hr[i]).norm() / hr[i].norm()), 5)
            rows.append(row)
        print(f"step {b.step} {b.kind} max_end {max(s.end for s in b.seqs)}: device {r['toks']} ref {toks} "
              f"({time.time() - t:.0f} s)", flush=True)
    errs = [x["hidden_rel_err"] for x in rows if "hidden_rel_err" in x]
    res = dict(token_agreement=f"{agree}/{nt}", max_hidden_rel_err=max(errs) if errs else None,
               median_hidden_rel_err=sorted(errs)[len(errs) // 2] if errs else None, rows=rows, layer_trace=layer_rows)
    with open(os.path.join(args.out, "compare.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))
    return 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["device", "ref"])
    ap.add_argument("--layout", default="v1cp-c32")
    ap.add_argument("--weights", default="shards:/scratch/models/ergo/shards-v1-c32-exact:4")
    ap.add_argument("--global-pages", type=int, default=48, help="per rank (= per stripe), incl. the scratch page")
    ap.add_argument("--local-pages", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--max-context", type=int, default=1048576)
    ap.add_argument("--max-tokens", type=int, default=4)
    ap.add_argument("--workload", default='[{"len": 15000}, {"len": 3000}, {"len": 700}]')
    ap.add_argument("--options", default="{}", help='engine options, e.g. {"moe_impl": "nki_decode"}')
    ap.add_argument("--fr", default="", help='the fr restart pattern instead of --workload: {"lens": [71, 90, 60, 94], '
                    '"cuts": [34, 27, 4, 22, 3], "max_tokens": 40} ({} = these defaults)')
    ap.add_argument("--prof", default="{}", help='scheduler profile overrides, e.g. {"sp_prefill": true, "max_seqs": 8}')
    ap.add_argument("--scenario", default="", choices=["", "fr-restart"], help="fr-restart: the standard fr-restart "
                    "case (module docstring)")
    ap.add_argument("--trace-hits", action="store_true", help="per-layer rows of rank 0's prefix-hit prefills (the "
                    "replay compares attention / layer outputs per layer)")
    ap.add_argument("--host-pages", type=int, default=0, help="host KV tier (pages; the replay applies the same ops)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/cp_check"))
    ap.add_argument("--run", default=None)
    ap.add_argument("--ref-model", default="/scratch/models/ergo/mxfp4")
    args = ap.parse_args(argv)
    if args.scenario == "fr-restart":  # the standard fr-restart case (module docstring): 4 records staggered by
        #   max_tokens (lone-group prefix-hit restarts at start 128, 8-53 tail rows), no SP prefill (the reference replays
        #   SP too, but this keeps the failing shape alone), per-layer trace of the restarts
        args.fr = args.fr or json.dumps({"max_tokens": [40, 45, 50, 55]})
        if args.prof == "{}":
            args.prof = json.dumps(FR_PROF)
        args.trace_hits = True
    sys.exit(device(args) if args.mode == "device" else ref(args))


if __name__ == "__main__":
    main()
