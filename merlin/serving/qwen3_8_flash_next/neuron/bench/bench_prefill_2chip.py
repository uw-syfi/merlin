"""Prefill chunks on one 2-chip replica (8 ranks, AGENTX_2CHIP's layout: attention TP8 x DP1, MoE EP8, sharded QSA
kv_shards 4, sampling head sample_k 64): where a chunk's time goes and what sequence-parallel prefill changes.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_prefill_2chip \
        --variants all_reduce,reduce_scatter_all_gather --grans layer,op

One SPMD group on the job's first 8 cores, the engine's real stage programs on the probe's synthetic checkpoint
(probe_2chip/synth.py: BF16 weights of the real shapes; layers 0-7 = GDN, GDN + PLE, GDN, QSA, GDN x3, QSA, so per-
layer regions extrapolate to the 36 + 12 layers of the model). `--variants` are EngineConfig.tp_collective values:
"all_reduce" is the replicated program (every rank runs HC on all T rows; the parent revision's only program at
TP8 x DP1), "reduce_scatter_all_gather" the sequence-parallel prefill (program.seq_parallel). Same engine, same
weights: the variant only rebuilds the stage lists. A "+rs" suffix (numerics control) runs every remaining all-reduce
whose rows split over its group as reduce-scatter + all-gather, the decomposition sequence parallelism uses: SP and
"all_reduce+rs" then differ only in where the per-row ops run (T / 8 rows per rank vs all T).

Per variant, granularity and shape (T, C bucket, chunk end position): `--iters` timed steps (host input build +
region launches + ids readback: wall ms; launch / wait split), then `--prof` steps under the NRT system profile on
rank 0 (device busy per step, span, device ms per region in launch order). The chunk is T random token ids (so the
MoE routes over all experts as real text does) ending at the given position over borrowed free KV blocks. Each row
also records the step's launches, collective stages by kind and scope, and host syncs.

Correctness (`--check`), per context in `--check-ctx`: one prompt of that many tokens (seeded random ids; with
`--model real`, natural text through the checkpoint's tokenizer) is prefilled from position 0 on a fresh request per
granularity (`--check-grans`) x variant x chunk T (`--check-T`); the last chunk is the same `CHECK_TAIL` tokens in
every run and is traced: per-layer streams, full-vocab logits of every row (TP gather), and at op granularity layer
0's stage outputs (`L0_STAGES`; token slices gathered over the TP group under sequence parallelism), so the first
stage where two programs part is visible. Reported: per-run ids of every chunk, and for each run against the first
one ("cmp") and for every pair of runs ("pairs"): relative errors per traced tensor (with the share of differing
elements for layer 0), argmax agreement and top-5 overlap of the logits, bit equality. A T=2048 run against the
same program's T=512 run is the chunking control (the BF16 noise of a different chunking).

`--model real` runs the same layers on the FP8 checkpoint's real weights (probe_2chip/fp8_slice.py: experts
dequantised to BF16; synthetic PLE n-gram slice), for numerics on real activations and routing.

Rows -> $VIBESYS_ARTIFACTS_DIR/prefill_2chip[_TAG].jsonl, check -> prefill_check[_TAG].json. A watchdog kills the
rank group when no rank makes progress for --stall seconds and prints where each rank stopped (exit 124).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import traceback
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_prefill_2chip import kernel_sha
from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common

CHECK_TAIL = 100  # tokens of the last (traced) chunk of every correctness run
L0_STAGES = ("L0.ax", "L0.ainj", "L0.ay_part", "L0.ay", "L0.s_attn", "L0.mx", "L0.minj", "L0.moe.part", "L0.my",
             "L0.out")  # layer 0's stage outputs, traced when they are region outputs (op granularity)
LAYERS = tuple(range(8))
SYSFS = "/sys/class/neuron_device/neuron{dev}/neuron_core{pc}/stats/memory_usage/device_mem"


def device_memory(core: int) -> dict:
    """The Neuron driver's device-memory counters of logical core `core` (LNC2: physical cores 2 (core % 4) and
    2 (core % 4) + 1 of device core // 4): {physical core: {category: bytes}}."""
    out = {}
    for pc in (2 * (core % 4), 2 * (core % 4) + 1):
        d = Path(SYSFS.format(dev=core // 4, pc=pc))
        if not d.is_dir():
            continue
        row = {}
        for c in sorted(d.iterdir()):
            f = c / "total" if c.is_dir() else c
            if f.is_file():
                try:
                    row[c.name] = int(f.read_text().split()[0])
                except (OSError, ValueError, IndexError):
                    pass
        out[f"nc{pc}"] = row
    return out


def _shapes(s: str) -> list[tuple[int, int, int]]:
    out = []
    for p in s.split(","):
        if p.strip():
            T, C, end = (int(x) for x in p.split(":"))
            assert end <= C and end >= T, (T, C, end)
            out.append((T, C, end))
    return out


def _region_class(r) -> str:
    """Layer-granularity region -> class: embed / gdn_layer / gdn_ple_layer / qsa_front / qsa_back / head."""
    kinds = set(r.kinds)
    if any(k.startswith("qsa_") and k.endswith("_front") for k in kinds):
        return "qsa_front"
    if any(k.startswith("qsa_") and k.endswith("_back") for k in kinds):
        return "qsa_back"
    if "gdn_prefill" in kinds:
        return "gdn_ple_layer" if "ple_post" in kinds else "gdn_layer"
    if "embed" in kinds:
        return "embed"
    return "head"


# --------------------------------------------------------------------------------------------------- rank side
def rank_main(rank: int, world: int, pack) -> None:
    a, hb_dir, out_path = pack
    beat = common.Beat(hb_dir, rank)
    beat("start")
    os.chdir(common.fresh_tmp(f"ncc_prefill_r{rank}_"))
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import fp8_slice, synth

    if a.model == "real":
        fp8_slice.patch()
    else:
        synth.patch(4)
    model_dir = fp8_slice.MODEL_DIR if a.model == "real" else synth.MODEL_DIR
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import DEFAULT_IMPLS, EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier, logger, precompile_scope
    from merlin.serving.qwen3_8_flash_next.neuron.engine.profile import export_executions
    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Request

    log = logger(rank)
    core = int(os.environ["NEURON_RT_VISIBLE_CORES"])  # this rank's logical core (common._rank_entry)
    variants, grans = a.variants.split(","), a.grans.split(",")
    shapes, op_shapes = _shapes(a.shapes), _shapes(a.op_shapes)
    check_ctx = [int(x) for x in a.check_ctx.split(",") if x.strip()] if a.check else []
    check_T = [int(x) for x in a.check_T.split(",")]
    check_grans = a.check_grans.split(",") if a.check_grans else ["layer" if "layer" in grans else grans[0]]
    Ts = sorted({T for T, _, _ in shapes + op_shapes} | (set(check_T) if check_ctx else set()))
    Cs = sorted({C for _, C, _ in shapes + op_shapes} | {16384})
    maxC = max(Cs)
    nb = max(maxC, max(check_ctx, default=0) + 2048) // 128 + 9
    ecfg = EngineConfig(model_dir=model_dir, layers=LAYERS, world=world, tp=8, ep=8, dp_mode="replicate",
                        tp_collective=variants[0].partition("+")[0], granularity=grans[0], mtp_k=0, load_mtp=False,
                        prefill_buckets=tuple(Ts), decode_buckets=(1,), context_buckets=tuple(Cs), num_slots=4,
                        num_blocks=nb, kv_shards=4, sample_k=64,
                        impls=dict(DEFAULT_IMPLS, **dict(kv.split("=", 1) for kv in a.impl)))
    t0 = time.time()
    eng = Engine(ecfg, rank, world, log=log)
    beat(f"engine ready ({time.time() - t0:.0f}s, weights {eng.weight_bytes / 2**30:.2f} GiB, pools "
         f"{eng.pool_bytes / 2**30:.2f} GiB)")
    meta0 = dict(model=a.model, world=world, tp=8, ep=8, kv_shards=4, chips=world // 4, layers=list(LAYERS),
                 dtype="bf16",
                 weight_gib=eng.weight_bytes / 2**30, pool_gib=eng.pool_bytes / 2**30, num_blocks=nb,
                 impls=ecfg.impls, sample_k=ecfg.sample_k, sync_every=eng.sync_every, core=core,
                 hbm_loaded=device_memory(core), kernels=kernel_sha())

    ar0 = prog._all_reduce
    gsize = {"tp": 8, "world": world, "kv": 4}

    def ar_rsag(x, scope="tp"):  # numerics control: an all-reduce as reduce-scatter + all-gather (rows split)
        if x.dim() and x.shape[0] % gsize[scope] == 0:
            return prog._all_gather(prog._reduce_scatter(x, scope), scope)
        return ar0(x, scope)

    def set_variant(v, g):
        base, _, mod = v.partition("+")
        ecfg.tp_collective = base
        prog._all_reduce = ar_rsag if mod == "rs" else ar0
        eng.set_granularity(g)
        eng._stages.clear()  # stage lists depend on tp_collective (program.seq_parallel)
        eng._region_cache.clear()
        eng._templates.clear()

    gen = torch.Generator().manual_seed(4321)

    def chunk_inputs(T, C, end):
        """`Engine.synthetic_inputs` with T random token ids ending at `end` (borrowed free blocks, no state)."""
        fake = Request(-1, 0, ngram_ctx=[eng.cfg.eos_token_id] * (eng.cfg.ngram_size - 1), slots=[0])
        fake.blocks = list(eng.state.free_blocks[:C // 32])
        fake.seq_len = end - T
        toks = torch.randint(1000, 200000, (T,), generator=gen).tolist()
        return eng._prefill_inputs((fake, toks), T, C, samp=(0.0, 0.0, 0.0, 0.0))

    def step(T, C, end):
        t = time.perf_counter()
        inp = chunk_inputs(T, C, end)
        t1 = time.perf_counter()
        env = eng.run_regions(("prefill", 1), inp)
        t2 = time.perf_counter()
        env["next_ids"].cpu()
        t3 = time.perf_counter()
        eng._hold = []
        return (t1 - t) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t3 - t) * 1e3

    def flag_wait(name):
        f = Path(hb_dir) / name
        while not f.exists():
            time.sleep(3)

    def precompile(tag, grp):
        """Rank 0 compiles the group's programs (native precompile; the other ranks wait), then all load them."""
        flag = f"compiled_{tag}"
        if rank == 0:
            beat(f"precompile {tag} {grp}")
            t = time.time()
            try:
                with precompile_scope():
                    for T, C, _ in grp:
                        eng.run_regions(("prefill", 1), eng._prefill_inputs(None, T, C))
                eng._hold = []
                msg = "ok"
            except Exception as e:  # noqa: BLE001 - the shapes then compile on their first real call
                msg = f"failed: {type(e).__name__}: {str(e)[:300]}"
            beat(f"precompile {tag} {msg} ({time.time() - t:.0f}s)")
            (Path(hb_dir) / flag).write_text(msg)
        else:
            flag_wait(flag)
        barrier()

    def counts(regs):
        coll: dict = {}
        for r in regs:
            for s in r.stages:
                if s.kind in prog.COLLECTIVE_KINDS:
                    coll[s.kind] = coll.get(s.kind, 0) + 1
        return dict(launches=len(regs), coll_regions=sum(r.has_collective for r in regs), coll_stages=coll,
                    # rt.wait every sync_every regions + the ids readback (engine.run_regions / _finish)
                    host_syncs=len(regs) // eng.sync_every + 1, templates=len({r.template for r in regs}))

    def timing(v, g):
        set_variant(v, g)
        todo = shapes if g != "op" else op_shapes
        if not todo:
            return
        by_c: dict = {}
        for sh in todo:
            by_c.setdefault(sh[1], []).append(sh)
        for C, grp in sorted(by_c.items()):
            precompile(f"{v}_{g}_{C}", grp)
        for T, C, end in todo:
            tag = f"{v} {g} T={T} C={C} end={end}"
            row = dict(kind="prefill_step", impl=f"engine_{g}", backend="device", provenance="",
                       args=dict(variant=v, seq_parallel=prog.seq_parallel(ecfg, "prefill"), granularity=g, T=T,
                                 C=C, end=end, layout="tp8_dp1_ep8_ks4", layers=list(LAYERS)),
                       device_ms=0.0, meta=dict(meta0))
            err = None
            try:
                beat(f"{tag} warm")
                t = time.time()
                for _ in range(a.warm):
                    step(T, C, end)
                row["meta"]["warm_s"] = time.time() - t
                row["meta"]["hbm_after_warm"] = device_memory(core)  # every program so far is loaded
                barrier()
                beat(f"{tag} timed")
                times = [step(T, C, end) for _ in range(a.iters)]
                barrier()
                beat(f"{tag} profile")
                regs = eng.regions(("prefill", 1))
                row["meta"].update(counts(regs))
                prof_dir = Path(common.fresh_tmp(f"prof_r{rank}_"))
                rtm = None
                if rank == 0:
                    rtm = torch.classes.neuron.Runtime()
                    rtm.start_profiling(str(prof_dir), ["system_profile"], [0], None, None)
                n0 = eng.launches
                try:
                    for _ in range(a.prof):
                        step(T, C, end)
                finally:
                    if rank == 0:
                        rtm.stop_profiling()
                per_step = (eng.launches - n0) // a.prof
                barrier()
                if rank == 0:
                    ex = export_executions(prof_dir)
                    ok = len(ex) == per_step * a.prof and per_step == len(regs)
                    busy = [sum(e[2] for e in ex[i * per_step:(i + 1) * per_step]) for i in range(a.prof)]
                    span = [ex[(i + 1) * per_step - 1][1] - ex[i * per_step][0] for i in range(a.prof)]
                    per_reg, by_cls = [], {}
                    for j, r in enumerate(regs):
                        vals = [ex[i * per_step + j][2] for i in range(a.prof) if i * per_step + j < len(ex)]
                        ms = statistics.median(vals) if vals else None
                        cls = _region_class(r) if g != "op" else r.kinds[0]
                        per_reg.append(dict(name=r.name, cls=cls, kinds=list(r.kinds), template=r.template,
                                            coll=r.has_collective, device_ms=ms))
                        if ms is not None:
                            by_cls.setdefault(cls, [0, 0.0])
                            by_cls[cls][0] += 1
                            by_cls[cls][1] += ms
                    col = list(zip(*times))
                    srt = sorted(col[3])
                    row["device_ms"] = statistics.median(busy)
                    row["meta"].update(
                        prof_ok=ok, n_exec=len(ex), step_span_ms=statistics.median(span), step_busy_samples=busy,
                        per_region=per_reg, by_class={k: dict(n=n, ms=ms) for k, (n, ms) in by_cls.items()},
                        build_ms_p50=statistics.median(col[0]), launch_ms_p50=statistics.median(col[1]),
                        wait_ms_p50=statistics.median(col[2]), wall_ms_p50=statistics.median(col[3]),
                        wall_ms_p10=srt[len(srt) // 10], wall_ms_p90=srt[int(0.9 * (len(srt) - 1))],
                        wall_samples=col[3], env=common.env_meta())
                import shutil

                shutil.rmtree(prof_dir, ignore_errors=True)
            except Exception as e:  # noqa: BLE001 - recorded; the next shape still runs
                err = f"{type(e).__name__}: {str(e)[:600]}"
                log(f"[{tag}] FAILED {err}\n{traceback.format_exc()[-2000:]}")
                row["error"] = err
            try:
                barrier()
            except Exception:  # noqa: BLE001
                pass
            if rank == 0:
                common.write_row(Path(out_path), row)
            beat(f"{tag} done ({'error' if err else 'ok'})")

    trace0 = eng._trace

    def trace_more(env, rows, n_rows, phase):
        """The engine trace + full-vocab logits (TP gather) + layer 0's stage outputs when they are region outputs
        (op granularity), token slices gathered over the TP group like the streams."""
        import torch.distributed as dist

        tr = trace0(env, rows, n_rows, phase)
        N, sp = env["positions"].shape[0], prog.seq_parallel(ecfg, phase)

        def gather(t, dim=0):
            parts = [torch.empty_like(t) for _ in range(ecfg.tp)]
            dist.all_gather(parts, t.contiguous(), group=eng._tpg)
            return torch.cat(parts, dim)

        for k in L0_STAGES:
            if env.get(k) is not None:
                t = env[k].cpu()
                tr[f"op.{k}"] = (gather(t) if sp and t.shape[0] * ecfg.tp == N else t)[:n_rows].float()
        tr["logits_full"] = gather(tr["logits_local"].float(), -1)
        return tr

    eng._trace = trace_more

    def check():
        res = dict(kind="prefill_check", model=a.model, ctx=check_ctx, tail=CHECK_TAIL, check_T=check_T,
                   check_grans=check_grans, runs={}, cmp={}, pairs={})
        try:
            for n in check_ctx:
                prompt = (fp8_slice.text_prompt(n) if a.model == "real" else
                          torch.randint(1000, 200000, (n,), generator=torch.Generator().manual_seed(77 + n)).tolist())
                head = len(prompt) - CHECK_TAIL
                traces = {}
                for g in check_grans:
                    for v in variants:
                        set_variant(v, g)
                        ends = sorted({min(e, head) for T in check_T for e in range(T, head + T, T)} | {len(prompt)})
                        precompile(f"check_{v}_{g}_n{n}", sorted({(T, eng._ctx_bucket(e), 0) for T in check_T
                                                                  for e in ends}))
                        for T in check_T:
                            name = f"{v}_{g}_T{T}_n{n}"
                            beat(f"check {name}")
                            t = time.time()
                            r = eng.new_request(group=0)
                            bounds = list(range(0, head, T)) + [head]
                            ids = []
                            for k, s0 in enumerate(bounds):
                                s1 = bounds[k + 1] if k + 1 < len(bounds) else len(prompt)
                                last = s1 == len(prompt)
                                out = eng.prefill_step([(r, prompt[s0:s1])], T=T, trace=last,
                                                       follow=None if last else [prompt[s1]],
                                                       sampling=[(0.0, 0.0, 0.0, 0.0)])
                                ids.append(out[0][0])
                            tr = out[2]
                            traces[name] = {k: v_ for k, v_ in tr.items() if v_ is not None}
                            res["runs"][name] = dict(chunks=len(ids), ids=ids, s=time.time() - t)
                            eng.release(r)
                            beat(f"check {name} done ({time.time() - t:.0f}s, last id {ids[-1]})")
                names = list(traces)
                ref = traces[names[0]]

                def rel(x, y):
                    x, y = x.float(), y.float()
                    return float((x - y).norm() / y.norm().clamp_min(1e-30))

                def compare(tr, ref):
                    keys = [k for k in ref if k in tr]
                    c = {k: rel(tr[k], ref[k]) for k in keys}
                    for k in keys:  # share of differing elements: rounding noise (few) vs a systematic fault (all)
                        if k.startswith("op.") or k == "layers.0.out":
                            c[f"{k}.diff_frac"] = float((tr[k] != ref[k]).float().mean())
                    lg, lr = tr["logits_full"].float(), ref["logits_full"].float()
                    c["argmax_agree"] = float((lg.argmax(-1) == lr.argmax(-1)).float().mean())
                    ta, tb = lg.topk(5, -1).indices, lr.topk(5, -1).indices
                    c["top5_overlap"] = float((ta[:, :, None] == tb[:, None, :]).any(-1).float().mean())
                    c["max_rel_layer"] = max(v_ for k, v_ in c.items() if k.startswith("layers.") and
                                             not k.endswith("diff_frac"))
                    c["bit_equal"] = all(torch.equal(tr[k], ref[k]) for k in keys)
                    return c

                for name, tr in traces.items():
                    res["cmp"][name] = compare(tr, ref)
                for i, ka in enumerate(names):
                    for kb in names[i + 1:]:
                        res["pairs"][f"{ka} | {kb}"] = compare(traces[ka], traces[kb])
        except Exception as e:  # noqa: BLE001
            res["error"] = f"{type(e).__name__}: {str(e)[:600]}"
            log(f"[check] FAILED {res['error']}\n{traceback.format_exc()[-2000:]}")
        if rank == 0:
            Path(str(out_path).replace("prefill_2chip", "prefill_check").replace(".jsonl", ".json")).write_text(
                json.dumps(res, indent=1, default=str))
            print("CHECK " + json.dumps({k: {kk: c.get(kk) for kk in ("logits_full", "max_rel_layer", "argmax_agree",
                                                                      "top5_overlap")}
                                         for k, c in res["cmp"].items()}), flush=True)
        try:
            barrier()
        except Exception:  # noqa: BLE001
            pass

    # layer programs of both variants first, then the correctness runs (they reuse them), then op granularity
    for gi, g in enumerate(grans):
        for v in variants:
            timing(v, g)
        if gi == 0 and check_ctx:
            check()

    beat("finished")


# --------------------------------------------------------------------------------------------------- parent
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="all_reduce,reduce_scatter_all_gather")
    ap.add_argument("--grans", default="layer,op")
    ap.add_argument("--shapes", default="512:16384:16384,2048:16384:16384,512:131072:90112,2048:131072:90112,"
                                        "512:262144:204800,2048:262144:204800", help="T:C:end at --grans != op")
    ap.add_argument("--op-shapes", default="512:131072:90112,2048:131072:90112", help="T:C:end at op granularity")
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--prof", type=int, default=3)
    ap.add_argument("--check", type=int, default=1)
    ap.add_argument("--check-ctx", default="6244,90212", help="prompt lengths of the correctness runs")
    ap.add_argument("--check-T", default="512,2048", help="chunk sizes of the correctness runs")
    ap.add_argument("--check-grans", default="", help="granularities of the correctness runs (default: layer)")
    ap.add_argument("--model", choices=("synth", "real"), default="synth",
                    help="synth: probe_2chip/synth.py weights; real: the FP8 checkpoint (probe_2chip/fp8_slice.py)")
    ap.add_argument("--tag", default="", help="suffix of the output file names")
    ap.add_argument("--stall", type=float, default=3600.0, help="watchdog: seconds without progress before a kill")
    ap.add_argument("--impl", action="append", default=[], metavar="KEY=VALUE",
                    help="EngineConfig.impls override, repeatable (e.g. hc_mix=nki_fused)")
    a = ap.parse_args()
    os.environ.setdefault("NEURON_LIBTORCH_PARALLEL_COMPILE_WORKERS", "8")
    cores = common.job_cores(8)
    out = common.out_dir()
    print(json.dumps(dict(bench="prefill_2chip", cores=cores, chips=common.chip_layout(cores), args=vars(a),
                          env=common.env_meta(), kernels=kernel_sha())), flush=True)
    hb = Path(common.fresh_tmp("hb_prefill_"))
    out_path = out / f"prefill_2chip{'_' + a.tag if a.tag else ''}.jsonl"
    rc = common.spawn_watched(rank_main, cores, (a, str(hb), str(out_path)), hb, a.stall, "prefill")
    if rc:
        common.write_row(out_path, dict(kind="group_exit", impl="engine", args={}, device_ms=0.0,
                                        error=f"rank group exited {rc}" + (" (stall)" if rc == 124 else "")))
    return rc


if __name__ == "__main__":
    common.main_guard(main)
