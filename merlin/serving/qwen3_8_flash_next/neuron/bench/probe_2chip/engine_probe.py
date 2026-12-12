"""2-chip engine-slice probe: the AgentX engine (profile X's ops) on 8 ranks = 2 Trainium2 chips, synthetic weights.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip.engine_probe \
        --configs tp8ks4,tp4ks2 --grans op,block

One SPMD group per layout config, each on the job's first 8 cores (one process per logical core):

  tp8ks4  attention TP8 x DP1, MoE EP8, QSA cache sharded over the 4 ranks of each KV head (profile X's layout)
  tp4ks2  attention TP4 x DP2 (one TP group per chip), MoE EP8 across both chips, QSA cache sharded over the 2
          ranks of each KV head. NOT an engine layout (ops/qsa_sharded.py fixes KV_SHARDS = 4 and tp = 8): the probe
          rebinds the module constants (synth.py) to time the same region math at TP4 shapes
  tp4ks1  attention TP4 x DP2, MoE EP8, unsharded QSA (every rank holds its KV head's whole cache: profile A's QSA,
          which the engine supports at tp 4)

Everything else is profile X's engine config (service/profiles.py "X"): split DP, MoE all-gather dispatch with the
decode dedup, tp_collective reduce_scatter_all_gather, default op impls, exact sampling head (sample_k 64), MTP off.
The model is the layer slice `--layers` (default 0-7 = [GDN, GDN + PLE, GDN, QSA, GDN x3, QSA]) + embed + final
head: at block granularity its regions are the full model's first block, one middle block and the last block.

Per granularity (`op`: every op / collective its own region; `block`: the served cut at each QSA back) and step
shape, after warm-up: `--iters` timed steps (host input build + region launches + the ids readback, wall ms), then
`--prof` steps under the NRT system profile on rank 0 (device busy per step, step span, device ms per region by
launch order). Shapes: decode B rows per DP group at context bucket C (all rows at position C - 1 over one shared
block table), prefill one chunk of T tokens ending at C in DP group 0 (other groups idle: busy 1).

Self-check: after timing, one request per DP group (2,500 seeded random tokens; group 0's is the same in every
layout) is prefilled in 512-token chunks at C = 16k and decoded one step, the last chunk and the decode step with
the engine's trace (op granularity); rank 0 saves group 0's per-layer streams and ids (selfcheck_<config>.pt). The layouts compute the same
function on the same synthetic weights, so summarize.py compares them across configs (BF16 tolerance).

Rows -> $VIBESYS_ARTIFACTS_DIR/engine_<config>.jsonl. Rank 0 compiles each shape group first (native precompile, the
other ranks wait), then every rank runs it from the persistent cache. A watchdog kills a group whose ranks make no
progress for --stall seconds and prints where each rank stopped.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

from . import common

CONFIGS = {"tp8ks4": dict(tp=8, ks=4), "tp4ks2": dict(tp=4, ks=2), "tp4ks1": dict(tp=4, ks=1)}


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def _pairs(s: str) -> list[tuple[int, int]]:
    out = []
    for p in s.split(","):
        if p.strip():
            a, b = p.split(":")
            out.append((int(a), int(b)))
    return out


def _layers(s: str) -> tuple[int, ...]:
    lo, hi = (int(x) for x in s.split("-"))
    return tuple(range(lo, hi + 1))


# --------------------------------------------------------------------------------------------------- rank side
def rank_main(rank: int, world: int, pack) -> None:
    a, cfgname, hb_dir, out_path = pack
    beat = common.Beat(hb_dir, rank)
    beat(f"{cfgname} start")
    os.chdir(common.fresh_tmp(f"ncc_{cfgname}_r{rank}_"))
    import torch
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    from . import synth

    c = CONFIGS[cfgname]
    tp, ks = c["tp"], c["ks"]
    synth.patch(ks)
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier, logger, precompile_scope
    from merlin.serving.qwen3_8_flash_next.neuron.engine.profile import export_executions

    log = logger(rank)
    Bs, Cs = _ints(a.decode_B), _ints(a.contexts)
    pre = _pairs(a.prefill)
    blk_dec = _pairs(a.block_decode) if a.block_decode else [(B, C) for B in Bs for C in Cs]
    selfcheck_C = 16384
    ctx = sorted(set(Cs) | {C for _, C in pre} | {C for _, C in blk_dec} | {selfcheck_C})
    Ts = sorted({T for T, _ in pre} | {512})
    nb = max(ctx) // (32 * ks) + 1 + 8
    if a.selfcheck:  # the self-check request owns its blocks (C = 16k) besides the borrowed calibration tables
        nb += selfcheck_C // (32 * ks)
    ecfg = EngineConfig(model_dir=synth.MODEL_DIR, layers=_layers(a.layers), world=world, tp=tp, ep=world,
                        dp_mode="split", moe_dispatch="all_gather", tp_collective="reduce_scatter_all_gather",
                        granularity=a.grans.split(",")[0], mtp_k=0, load_mtp=False, prefill_buckets=tuple(Ts),
                        decode_buckets=tuple(sorted(set(Bs) | {B for B, _ in blk_dec} | {1})),
                        context_buckets=tuple(ctx), num_slots=32, num_blocks=nb, kv_shards=ks, sample_k=64)
    t0 = time.time()
    eng = Engine(ecfg, rank, world, log=log)
    beat(f"{cfgname} engine ready ({time.time() - t0:.0f}s, weights {eng.weight_bytes / 2**30:.2f} GiB, pools "
         f"{eng.pool_bytes / 2**30:.2f} GiB)")
    G = eng.n_groups
    meta0 = dict(config=cfgname, tp=tp, dp=G, ep=world, kv_shards=ks, world=world, chips=world // 4,
                 layers=list(ecfg.layers), weight_gib=eng.weight_bytes / 2**30, pool_gib=eng.pool_bytes / 2**30,
                 kv_pool_gib=eng.kv_pool_bytes / 2**30, num_blocks=nb, impls=ecfg.impls,
                 tp_collective=ecfg.tp_collective, moe_dispatch=ecfg.moe_dispatch, sample_k=ecfg.sample_k)

    def inputs(phase, n, C):
        if phase == "decode":
            return eng.synthetic_inputs("decode", n, C)
        busy = [g == 0 for g in range(G)]
        inp = eng.synthetic_inputs("prefill", n, C) if busy[eng.own] else eng._prefill_inputs(None, n, C)
        inp["moe_live"] = eng._h2d(prog.moe_live_rows(eng.lay, busy, n))
        return inp

    def idle_inputs(phase, n, C):
        if phase == "decode":
            return eng._decode_inputs([], n, 1, C)
        return eng._prefill_inputs(None, n, C)

    def step(phase, n, C):
        t = time.perf_counter()
        inp = inputs(phase, n, C)
        t1 = time.perf_counter()
        env = eng.run_regions((phase, 1), inp)
        t2 = time.perf_counter()
        env["next_ids"].cpu()
        t3 = time.perf_counter()
        eng._hold = []
        return (t1 - t) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t3 - t) * 1e3

    def flag_wait(name):
        f = Path(hb_dir) / name
        while not f.exists():
            time.sleep(3)

    def precompile(g, key, grp):
        flag = f"compiled_{cfgname}_{g}_{key[0]}_{key[1]}"
        if rank == 0:
            beat(f"{cfgname} {g} precompile {grp}")
            t = time.time()
            try:
                with precompile_scope():
                    for ph, n, C in grp:
                        eng.run_regions((ph, 1), idle_inputs(ph, n, C))
                eng._hold = []
                msg = "ok"
            except Exception as e:  # noqa: BLE001 - the shapes then compile on their first real call
                msg = f"failed: {type(e).__name__}: {str(e)[:300]}"
            beat(f"{cfgname} {g} precompile {grp} {msg} ({time.time() - t:.0f}s)")
            (Path(hb_dir) / flag).write_text(msg)
        else:
            flag_wait(flag)

    done = 0
    for g in a.grans.split(","):
        eng.set_granularity(g)
        shapes = [("decode", B, C) for B in Bs for C in Cs] if g != "block" else [("decode", B, C) for B, C in blk_dec]
        shapes += [("prefill", T, C) for T, C in pre]
        if a.only_decode:
            shapes = [s for s in shapes if s[0] == "decode"]
        # compile on rank 0, grouped by (phase, C): a bounded wait per group (the watchdog sees a beat per group)
        groups: dict = {}
        for sh in shapes:
            groups.setdefault((sh[0], sh[2]), []).append(sh)
        for key, grp in groups.items():
            precompile(g, key, grp)
        barrier()
        for ph, n, C in shapes:
            tag = f"{cfgname} {g} {ph} n={n} C={C}"
            row = dict(kind=f"{ph}_step", impl=f"engine_{g}", backend="device", provenance="",
                       args=dict(layout=f"tp{tp}_dp{G}_ep{world}_ks{ks}", tp=tp, dp=G, ep=world, kv_shards=ks,
                                 world=world, chips=world // 4, granularity=g, phase=ph,
                                 **({"B": n} if ph == "decode" else {"T": n, "busy_groups": 1}), C=C,
                                 layers=list(ecfg.layers), dtype="bf16"),
                       device_ms=0.0, meta=dict(meta0))
            err = None
            try:
                beat(f"{tag} warm")
                t = time.time()
                for _ in range(a.warm):
                    step(ph, n, C)
                row["meta"]["warm_s"] = time.time() - t
                barrier()
                beat(f"{tag} timed")
                times = [step(ph, n, C) for _ in range(a.iters)]
                barrier()
                beat(f"{tag} profile")
                regs = eng.regions((ph, 1))
                prof_dir = Path(common.fresh_tmp(f"prof_{cfgname}_r{rank}_"))
                rtm = None
                if rank == 0:
                    rtm = torch.classes.neuron.Runtime()
                    rtm.start_profiling(str(prof_dir), ["system_profile"], [0], None, None)
                n0 = eng.launches
                try:
                    for _ in range(a.prof):
                        step(ph, n, C)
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
                    per_reg = []
                    for j, r in enumerate(regs):
                        v = [ex[i * per_step + j][2] for i in range(a.prof) if i * per_step + j < len(ex)]
                        per_reg.append(dict(name=r.name, kinds=list(r.kinds), template=r.template,
                                            coll=r.has_collective, device_ms=statistics.median(v) if v else None))
                    row["device_ms"] = statistics.median(busy)
                    col = list(zip(*times))
                    srt = sorted(col[3])
                    row["meta"].update(
                        prof_ok=ok, n_exec=len(ex), step_span_ms=statistics.median(span), step_busy_samples=busy,
                        n_regions=len(regs), n_coll_regions=sum(r.has_collective for r in regs),
                        n_templates=len({r.template for r in regs}), per_region=per_reg,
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
            done += 1
            beat(f"{tag} done ({'error' if err else 'ok'})")

    if a.selfcheck:
        beat(f"{cfgname} selfcheck")
        try:
            sg = "op" if "op" in a.grans.split(",") else "layer"
            eng.set_granularity(sg)  # the trace reads every layer's streams
            precompile(sg, ("selfcheck", selfcheck_C), [("prefill", 512, selfcheck_C), ("decode", 1, selfcheck_C)])
            barrier()
            # one request per DP group (group g: tokens seeded 1234 + g), so every TP group traces real rows; group 0's
            # request is the same in every layout (MoE rows are routed independently, so the other groups do not
            # change its result)
            # 2,500 prompt tokens in 512-token chunks: past 2,048 tokens (512 groups) the QSA selection is sparse, so
            # the last chunk and the decode step exercise the sharded top-k, candidate all-gather, counting kernel and
            # masked attention with a real selection
            reqs = []
            for gg in range(G):
                gen = torch.Generator().manual_seed(1234 + gg)
                reqs.append((eng.new_request(group=gg), torch.randint(1000, 200000, (2500,), generator=gen).tolist()))
            for s0 in range(0, 2500, 512):
                last = s0 + 512 >= 2500
                res = eng.prefill_step([(r, t[s0:s0 + 512]) for r, t in reqs], T=512, C=selfcheck_C, trace=last,
                                       follow=None if last else [t[s0 + 512] for _, t in reqs])
            nxt, _, ptr = res
            out, dtr = eng.decode_step([[r] for r, _ in reqs], trace=True)
            if rank == 0:
                keep = {k: v for k, v in ptr.items() if k.startswith("layers.") or k == "embed"}
                dkeep = {k: v for k, v in dtr.items() if k.startswith("layers.")}
                torch.save(dict(config=cfgname, prefill_next=nxt, decode_out=out, prefill=keep, decode=dkeep,
                                layers=list(ecfg.layers)), Path(out_path).parent / f"selfcheck_{cfgname}.pt")
            beat(f"{cfgname} selfcheck saved (prefill next {nxt}, decode {out})")
        except Exception as e:  # noqa: BLE001
            log(f"[{cfgname} selfcheck] FAILED {type(e).__name__}: {str(e)[:400]}\n{traceback.format_exc()[-2000:]}")
            if rank == 0:
                common.write_row(Path(out_path), dict(kind="selfcheck", impl="engine", args=dict(config=cfgname),
                                                      device_ms=0.0, error=f"{type(e).__name__}: {str(e)[:400]}"))
        try:
            barrier()
        except Exception:  # noqa: BLE001
            pass
    beat(f"{cfgname} finished ({done} shapes)")


# --------------------------------------------------------------------------------------------------- parent
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default="tp8ks4,tp4ks2")
    ap.add_argument("--grans", default="op,block")
    ap.add_argument("--layers", default="0-7")
    ap.add_argument("--decode-B", default="1,8,16")
    ap.add_argument("--contexts", default="16384,90112,204800")
    ap.add_argument("--prefill", default="512:90112,2048:90112", help="T:C pairs")
    ap.add_argument("--block-decode", default="", help="B:C pairs at block granularity (default: the decode grid)")
    ap.add_argument("--only-decode", action="store_true")
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--prof", type=int, default=5)
    ap.add_argument("--stall", type=float, default=2700.0, help="watchdog: seconds without progress before a kill")
    ap.add_argument("--selfcheck", type=int, default=1)
    a = ap.parse_args()
    os.environ.setdefault("NEURON_LIBTORCH_PARALLEL_COMPILE_WORKERS", "8")
    cores = common.job_cores(8)
    out = common.out_dir()
    print(json.dumps(dict(probe="engine", cores=cores, chips=common.chip_layout(cores), args=vars(a),
                          env=common.env_meta())), flush=True)
    rc_all = 0
    for cfgname in a.configs.split(","):
        hb = Path(common.fresh_tmp(f"hb_{cfgname}_"))
        out_path = out / f"engine_{cfgname}.jsonl"
        rc = common.spawn_watched(rank_main, cores, (a, cfgname, str(hb), str(out_path)), hb, a.stall, cfgname)
        if rc:
            common.write_row(out_path, dict(kind="group_exit", impl="engine", args=dict(config=cfgname), device_ms=0.0,
                                            error=f"rank group exited {rc}" + (" (stall)" if rc == 124 else "")))
        rc_all = rc_all or rc
    return rc_all


if __name__ == "__main__":
    common.main_guard(main)
