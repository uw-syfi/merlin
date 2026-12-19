"""Decode step timing of the full engine per region granularity (quiet-host wall + device), for the simulator's
launch constants.

    scripts/slice_run.sh 63720 logs/engine/decode_bench.log python -m flashnext.neuron.engine.decode_bench \
        --cores 0-31 --granularity layer,block,mixer,op --B 1,4,16 --mtp-k 0

For every granularity and per-group batch B: B synthetic requests per attention-DP group at position `--pos`
(state slots / KV blocks allocated, contents irrelevant for timing: every op is shape-static), `--warm` warm-up
steps, `--iters` timed decode steps (wall per step = launch + wait, host dispatch per region), then `--prof`
steps under the NRT system profile on rank 0 (device busy per step and per region, by launch order). Requests
are recycled every step (seq_len is reset) so the context bucket stays fixed. Rows -> logs/engine/full_decode_bench.jsonl
with host load average and the number of regions / collective regions per step.

Serving-profile mode (`--profile AGENTX_2CHIP`): the profile's engine (its EngineConfig kwargs, the real checkpoint,
`--num-blocks` local QSA blocks) on the job's cores (NEURON_RT_VISIBLE_CORES, NEURON_RT_ROOT_COMM_ID derived from the
first core as the service does), once per `--decode-granularity` value in its own process group (prefill-like
forwards stay at the profile's granularity), so each granularity's device memory is its own:

    python -m merlin.serving.qwen3_8_flash_next.neuron.engine.decode_bench --profile AGENTX_2CHIP \
        --decode-granularity layer,block --B 8,16 --C 16384,131072,262144 --num-blocks 1025

Per (B, C): B rows at position C - 1 sharing one block table of C // 32 blocks (the pool's free blocks reused
cyclically, so a 1,025-block pool serves any C: every op is shape-static), distinct state slots and seeded random
token ids (identical on every rank; MoE routing spreads as real text does). One first step (compile + load), `--warm`
steps, `--iters` timed steps (wall = host input build + region launches + ids readback, as Engine.decode_step), then
`--prof` steps under the NRT system profile (system_profile only) on rank 0: device busy per step, span, idle gaps and
device ms per region in launch order. Each logical core's device memory (driver sysfs) is sampled every 2 ms: peak per
shape during the first step and during the timed steps, the maximum over ranks. `--sync-every` times extra variants
at other Engine.sync_every values after every shape is done (e.g. 64: no mid-step wait at layer granularity).
Greedy agreement (`--agree-steps`): a few chat prompts prefilled (profile granularity) and decoded greedily at B = 8,
C = 16384 for that many steps per granularity; the parent compares the tokens and reports the first divergence with
the reference granularity's top-1 / top-2 logit margin there. Outputs under $VIBESYS_ARTIFACTS_DIR (else --out-dir):
decode_blocks.jsonl, agreement.json, kernels.json (SHA-256 of every NKI kernel module). A watchdog exits 124 with the
stalled stage when a rank makes no progress for --stall seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path


def main_rank(rank, world, a):
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier, logger

    from .config import EngineConfig
    from .engine import Engine
    from .profile import export_executions

    log = logger(rank)
    grans = a.granularity.split(",")
    ecfg = EngineConfig(layers=tuple(range(a.layers)), world=world, tp=a.tp, ep=a.ep, dp_mode=a.dp_mode, moe_dispatch=a.moe_dispatch, tp_collective=a.tp_collective, moe_a2a_cf=a.moe_a2a_cf,
                        granularity=grans[0], mtp_k=a.mtp_k, prefill_buckets=(128, 512, 2048),
                        decode_buckets=(1, 2, 4, 8, 16), context_buckets=(2048, 4096))
    eng = Engine(ecfg, rank, world, log=log)
    G = eng.n_groups
    L = a.mtp_k + 1
    for g_ in grans:
        eng.set_granularity(g_)
        for B in [int(x) for x in a.B.split(",")]:
            reqs = [[eng.new_request(group=g) for _ in range(B if a.phase == "decode" else 0)] for g in range(G)]

            def setup():
                for rs in reqs:
                    for r in rs:
                        r.seq_len = a.pos
                        r.ngram_ctx = [100, 101]
                        r.next_tok = 1234
                        r.drafts = [1234] * a.mtp_k
                        eng.state.allocs[r.group].ensure_blocks(r, a.pos + L + 1)

            def step():
                if a.phase == "prefill":  # idle-group chunks of T = B tokens (shape-static cost; nothing written)
                    eng.forwards = eng.forwards[-50:]
                    env = eng.run_regions(("prefill", 1), eng._prefill_inputs(None, B, a.C))
                    return eng._finish(env, "next_ids", T=B, C=a.C, B=1, rows=B)
                setup()
                return eng.decode_step(reqs)

            t0 = time.time()
            for _ in range(a.warm):
                step()
            barrier()
            log(f"[{g_} B={B}] warm {time.time() - t0:.0f}s")
            walls, launch, waits, disp = [], [], [], []
            eng.timing = []
            for _ in range(a.iters):
                eng.forwards = []
                t = time.perf_counter()
                step()
                walls.append((time.perf_counter() - t) * 1e3)
                launch.append(sum(f["launch_ms"] for f in eng.forwards))
                waits.append(sum(f["wait_ms"] for f in eng.forwards))
            per_region = {}
            for nm, ms in eng.timing:
                per_region.setdefault(nm, []).append(ms)
            eng.timing = None
            fw = eng.forwards
            barrier()
            dev = None
            if a.prof:
                rt_ = None
                prof_dir = Path(os.environ.get("TMPDIR", "/tmp")) / f"dbench_{g_}_{B}_{int(time.time())}_{rank}"
                if rank == 0:
                    prof_dir.mkdir(parents=True, exist_ok=True)
                    rt_ = torch.classes.neuron.Runtime()
                    rt_.start_profiling(str(prof_dir), ["system_profile"], [0], None, None)
                n0 = eng.launches
                for _ in range(a.prof):
                    step()
                per_step = (eng.launches - n0) // a.prof
                if rank == 0:
                    rt_.stop_profiling()
                    try:
                        ex = export_executions(prof_dir)
                        busy = [sum(b for _, _, b, _ in ex[i * per_step : (i + 1) * per_step]) for i in range(a.prof)]
                        span = [ex[(i + 1) * per_step - 1][1] - ex[i * per_step][0] for i in range(a.prof)]
                        regs = eng.regions(("decode", L) if a.phase == "decode" else ("prefill", 1))
                        nreg = len(regs)
                        reg_dev = {}
                        for i in range(a.prof):
                            chunk = ex[i * per_step : i * per_step + nreg]
                            for r_, e_ in zip(regs, chunk):
                                reg_dev.setdefault(r_.name, []).append(e_[2])
                        dev = dict(ok=len(ex) == per_step * a.prof, step_device_ms=statistics.median(busy),
                                   step_span_ms=statistics.median(span),
                                   per_region_device_ms={k: statistics.median(v) for k, v in reg_dev.items()})
                    except Exception as e:  # noqa: BLE001
                        dev = dict(error=str(e)[:200])
            barrier()
            regs = eng.regions(("decode", L) if a.phase == "decode" else ("prefill", 1))
            walls_s = sorted(walls)
            row = dict(kind=f"full_{a.phase}_step", phase=a.phase, granularity=g_, B_per_group=B, groups=G, rows=B * L * G, mtp_k=a.mtp_k,
                       L=L, pos=a.pos, C=a.C, layout=ecfg.layout(),
                       moe_dispatch=ecfg.moe_dispatch, tp_collective=ecfg.tp_collective, n_regions=len(regs),
                       n_coll_regions=sum(r.has_collective for r in regs),
                       n_templates=len({r.template for r in regs}), forwards_per_step=len(fw),
                       wall_ms_p50=statistics.median(walls), wall_ms_p10=walls_s[len(walls_s) // 10],
                       wall_ms_p90=walls_s[int(0.9 * (len(walls_s) - 1))], launch_ms_p50=statistics.median(launch),
                       wait_ms_p50=statistics.median(waits), wall_samples=walls,
                       host_dispatch_ms_per_region={k: statistics.median(v) for k, v in per_region.items()},
                       device=dev, host_loadavg=os.getloadavg(),
                       exec_barrier=os.environ.get("NEURON_RT_DISABLE_EXECUTION_BARRIER") != "1")
            if rank == 0:
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
                log(f"[{g_} B={B}] wall p50 {row['wall_ms_p50']:.1f} p10 {row['wall_ms_p10']:.1f} ms "
                    f"(launch {row['launch_ms_p50']:.1f}, wait {row['wait_ms_p50']:.1f}); regions {row['n_regions']} "
                    f"coll {row['n_coll_regions']}; device {dev and dev.get('step_device_ms')}; load {os.getloadavg()[0]:.1f}")
            for rs in reqs:
                for r in rs:
                    eng.release(r)
            barrier()


# ------------------------------------------------------------------------------------------ serving-profile mode
PROMPTS = (
    "What is the capital of France? Answer in one word, then explain why in two sentences.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "Explain why the sky is blue to a ten-year-old, in a short paragraph.",
    "List the planets of the solar system in order from the sun, with one fact about each.",
)
AGREE_B, AGREE_C = 8, 16384  # agreement decode shape (one of the timed shapes, so no extra compile)


def kernel_sha() -> dict:
    """SHA-256 of every NKI kernel module under ops/ and of the NKI cache-key module (recorded with every result)."""
    import hashlib

    ops = Path(__file__).resolve().parent.parent / "ops"
    files = sorted(ops.glob("*_nki.py")) + [ops.parent / "nki_cache_key.py"]
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


class Watchdog:
    """Exits the process (124) when beat() was not called for `stall` seconds, printing the last stage."""

    def __init__(self, stall: float, log):
        import threading

        self.stall, self.log, self.stage, self.t = stall, log, "start", time.time()
        threading.Thread(target=self._run, daemon=True).start()

    def beat(self, stage: str | None = None):
        self.t = time.time()
        if stage is not None:
            self.stage = stage

    def _run(self):
        while True:
            time.sleep(5)
            if time.time() - self.t > self.stall:
                self.log(f"WATCHDOG: no progress for {time.time() - self.t:.0f}s at stage {self.stage!r}; exiting")
                os._exit(124)


def _bench_rows(eng, B: int, C: int, ids: list[int], ctx: list[int]):
    """B rows at position C - 1 over one shared block table (free blocks reused cyclically, shard-aligned)."""
    from .state import Request

    free = eng.state.free_blocks
    S = eng.kv_shards
    n = len(free) // S * S
    blocks = [free[j % n] for j in range(C // 32)]
    rows = []
    for b in range(B):
        r = Request(-1 - b, b + 1, seq_len=C - 1, blocks=blocks, ngram_ctx=list(ctx), slots=[b + 1])
        r.group = eng.own
        rows.append((r, [ids[b]]))
    return rows


def _region_class(r) -> str:
    kinds = set(r.kinds)
    if len(r.stages) > 12:
        return "block"
    if any(k.endswith("_front") for k in kinds):
        return "qsa_front"
    if any(k.endswith("_back") for k in kinds):
        return "qsa_back"
    if "embed" in kinds:
        return "embed"
    if any(k.startswith("gdn") for k in kinds):
        return "gdn_layer"
    return "head"


def _top(eng, env, n_real: int, k: int = 5) -> list | None:
    """Per real row: the global top-k (logit, id), from the last layer's streams through the engine's debug head
    (final HC mix + lm_head, this rank's vocab shard; shards gathered over the TP group on the host). None when the
    streams are internal to a region (block granularity: the last block also holds the head)."""
    import torch
    import torch.distributed as dist

    last = env.get(eng.last_layer)
    if last is None:
        return None
    rows = torch.arange(n_real, dtype=torch.int64).to(eng.dev)
    lg = eng._dbg(last, eng.static_env["w.final_hc"], eng.static_env["w.head"], rows, eng.cfg.rms_norm_eps,
                  eng.cfg.hc_count).float().cpu().contiguous()  # [n_real, V / tp], vocab rows in rank order
    parts = [torch.empty_like(lg) for _ in range(eng.ecfg.tp)]
    dist.all_gather(parts, lg, group=eng._tpg)
    v, i = torch.topk(torch.cat(parts, dim=1), k, dim=1)
    return [[[round(float(x), 4), int(j)] for x, j in zip(v[b], i[b])] for b in range(n_real)]


def profile_rank(rank, world, a):
    import numpy as np
    import torch
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    from .config import EngineConfig
    from .dryrun import HbmPeak, device_memory, host_memory
    from .engine import Engine
    from .launch import barrier, logger
    from .profile import export_executions

    log = logger(rank)
    wd = Watchdog(a.stall, log)
    core = int(os.environ["NEURON_RT_VISIBLE_CORES"])
    prof = PROFILES[a.profile]
    kw = dict(prof.engine_kwargs(), model_dir=a.model_dir or prof.model_dir, decode_granularity=a.gran)
    if a.num_blocks:
        kw["num_blocks"] = a.num_blocks
    ecfg = EngineConfig(**kw)
    out_dir = Path(a.out_dir)
    t0 = time.time()
    wd.beat("construct")
    eng = Engine(ecfg, rank, world, log=log)
    eng.progress = lambda name: wd.beat()
    try:  # the sysfs core holding this rank's tensors (a container's visible index need not be it)
        from .dryrun import detect_core

        core = detect_core(eng.dev, rank, world, barrier) or core
    except ImportError:
        pass
    hbm = HbmPeak(core)
    head = dict(gran=a.gran, prefill_granularity=ecfg.granularity, construct_s=round(time.time() - t0, 1), core=core,
                impls=ecfg.impls,
                weight_bytes=eng.weight_bytes, pool_bytes=eng.pool_bytes, kv_layout=eng.kv_layout(),
                hbm_loaded=device_memory(core), host_loaded=host_memory())
    key = ("decode", 1)
    if rank == 0:
        (out_dir / f"head_{a.gran}.json").write_text(json.dumps(head))

    def gather(x):
        objs = [None] * world
        dist.all_gather_object(objs, x)
        return objs

    def step(B, C, i):
        eng._hold = []
        rng = np.random.default_rng(1000 * B + i)  # same ids on every rank (replicated batch)
        ids = rng.integers(1000, 200000, size=B).tolist()
        t = time.perf_counter()
        inp = eng._decode_inputs(_bench_rows(eng, B, C, ids, ids[:2]), B, 1, C)
        t1 = time.perf_counter()
        env = eng.run_regions(key, inp)
        t2 = time.perf_counter()
        eng._finish(env, "next_ids", B=B, rows=B, C=C)
        t3 = time.perf_counter()
        if len(eng.forwards) > 64:
            del eng.forwards[:-8]
        return dict(build=(t1 - t) * 1e3, launch=(t2 - t1) * 1e3, wait=(t3 - t2) * 1e3, wall=(t3 - t) * 1e3)

    def timed(B, C, n):
        ms = [step(B, C, i) for i in range(n)]
        med = {k: round(statistics.median(m[k] for m in ms), 3) for k in ms[0]}
        walls = sorted(m["wall"] for m in ms)
        return dict(wall_ms_p50=med["wall"], wall_ms_p10=round(walls[len(walls) // 10], 3),
                    wall_ms_p90=round(walls[int(0.9 * (len(walls) - 1))], 3), build_ms_p50=med["build"],
                    launch_ms_p50=med["launch"], wait_ms_p50=med["wait"], wall_samples=[round(m["wall"], 2) for m in ms])

    if a.warm_grid:  # the service's whole warm-up grid (prefill at the profile's granularity), HBM per shape
        from .state import BLOCK

        grid, failed, peaks = prof.warmup_shapes(BLOCK), [], {}
        hbm.take()

        def warm_log(*args):
            msg = " ".join(str(x) for x in args)
            if " FAILED (" in msg:
                failed.append(msg)
            if " warm" in msg:
                peaks[msg.split(" warm", 1)[1].split(" ok")[0].split(" FAILED")[0].strip()] = hbm.take()[0]
                wd.beat(msg)
            log(msg)

        t = time.time()
        eng.warmup(grid, log=warm_log)
        if prof.agentx:
            eng.warm_copy()
        grid_s = round(time.time() - t, 1)
        allp, allf, nows = gather(peaks), gather(failed), gather(hbm.read())
        if rank == 0:
            g = dict(kind="warm_grid", gran=a.gran, prefill_granularity=ecfg.granularity, shapes=len(grid),
                     warm_s=grid_s, failed=sorted({f for fs in allf for f in fs}),
                     hbm_peak_max={k: max(pk.get(k, 0) for pk in allp) for k in peaks},
                     hbm_now_max=max(nows), hbm_rank0_categories=device_memory(core), num_blocks=ecfg.num_blocks)
            with open(out_dir / "decode_blocks.jsonl", "a") as f:
                f.write(json.dumps(g) + "\n")
            log(f"[{a.gran}] warm grid: {len(grid)} shapes in {grid_s}s, failed {g['failed']}, peak max "
                f"{max(g['hbm_peak_max'].values()) / 1e9:.3f} GB")
        if any(allf):
            raise SystemExit(f"rank {rank}: warm-up grid shapes failed: {failed}")
        barrier()

    shapes = [(B, C) for B in a.B for C in a.C]
    rows = []
    for B, C in shapes:
        tag = f"[{a.gran} B={B} C={C}]"
        wd.beat(f"first step {tag}")
        hbm.take()
        t = time.time()
        try:
            step(B, C, 0)
            err = None
        except RuntimeError as e:  # e.g. nrt_tensor_allocate: the shape does not fit
            err = str(e)[:300]
        first_s = round(time.time() - t, 1)
        first_peak = hbm.take()[0]
        errs = gather(err)
        if any(errs):
            log(f"{tag} FIRST STEP FAILED: {[e for e in errs if e][:1]}")
            row = dict(gran=a.gran, B=B, C=C, ok=False, error=[e for e in errs if e][0],
                       hbm_first_peak=gather(first_peak))
            rows.append(row)
            if rank == 0:
                with open(out_dir / "decode_blocks.jsonl", "a") as f:
                    f.write(json.dumps(dict(row, kind="decode_blocks")) + "\n")
            raise SystemExit(f"rank {rank}: {tag} failed: {err}")
        wd.beat(f"timed {tag}")
        for i in range(a.warm):
            step(B, C, i + 1)
        barrier()
        res = timed(B, C, a.iters)
        steady_peak = hbm.take()[0]
        barrier()
        regs = eng.regions(key)
        dev = None
        if a.prof:
            wd.beat(f"profile {tag}")
            prof_dir = Path(os.environ.get("TMPDIR", "/tmp")) / f"dbp_{a.gran}_{B}_{C}_{int(time.time())}_{rank}"
            rt_ = None
            if rank == 0:
                prof_dir.mkdir(parents=True, exist_ok=True)
                rt_ = torch.classes.neuron.Runtime()
                rt_.start_profiling(str(prof_dir), ["system_profile"], [0], None, None)
            n0 = eng.launches
            for i in range(a.prof):
                step(B, C, 100 + i)
            per_step = (eng.launches - n0) // a.prof
            if rank == 0:
                rt_.stop_profiling()
                try:
                    ex = export_executions(prof_dir)
                    busy = [sum(e[2] for e in ex[i * per_step:(i + 1) * per_step]) for i in range(a.prof)]
                    span = [ex[(i + 1) * per_step - 1][1] - ex[i * per_step][0] for i in range(a.prof)]
                    per_reg = [[] for _ in regs]
                    for i in range(a.prof):
                        for j, e in enumerate(ex[i * per_step:i * per_step + len(regs)]):
                            per_reg[j].append(e[2])
                    reg_ms = [round(statistics.median(v), 4) for v in per_reg]
                    by_cls = {}
                    for r_, ms in zip(regs, reg_ms):
                        c = _region_class(r_)
                        by_cls.setdefault(c, [0, 0.0])
                        by_cls[c][0] += 1
                        by_cls[c][1] = round(by_cls[c][1] + ms, 4)
                    dev = dict(ok=len(ex) == per_step * a.prof and per_step == len(regs),
                               step_device_ms=round(statistics.median(busy), 3),
                               step_span_ms=round(statistics.median(span), 3),
                               step_idle_ms=round(statistics.median(s - b for s, b in zip(span, busy)), 3),
                               per_region_device_ms=list(zip([r_.name for r_ in regs], reg_ms)),
                               by_class=by_cls)
                except Exception as e:  # noqa: BLE001
                    dev = dict(error=str(e)[:300])
            barrier()
        mem = gather(dict(first=first_peak, steady=steady_peak, now=hbm.read()))
        row = dict(kind="decode_blocks", gran=a.gran, prefill_granularity=ecfg.granularity, B=B, C=C, ok=True,
                   n_regions=len(regs), n_templates=len({r_.template for r_ in regs}),
                   n_coll_regions=sum(r_.has_collective for r_ in regs), sync_every=eng.sync_every,
                   mid_step_waits=(len(regs) - 1) // eng.sync_every,
                   first_step_s=first_s, **res, device=dev,
                   hbm_first_peak_max=max(m["first"] for m in mem), hbm_steady_peak_max=max(m["steady"] for m in mem),
                   hbm_per_rank=mem, hbm_rank0_categories=device_memory(core) if rank == 0 else None,
                   num_blocks=ecfg.num_blocks, host_loadavg=os.getloadavg())
        rows.append(row)
        if rank == 0:
            with open(out_dir / "decode_blocks.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            d = dev or {}
            log(f"{tag} wall p50 {res['wall_ms_p50']:.2f} ms (build {res['build_ms_p50']:.2f}, launch "
                f"{res['launch_ms_p50']:.2f}, wait {res['wait_ms_p50']:.2f}); regions {len(regs)}; device "
                f"{d.get('step_device_ms')} span {d.get('step_span_ms')} idle {d.get('step_idle_ms')}; hbm peak "
                f"first {row['hbm_first_peak_max'] / 1e9:.3f} steady {row['hbm_steady_peak_max'] / 1e9:.3f} GB; "
                f"first step {first_s}s")

    # greedy agreement: chat prompts, prefill at the profile's granularity, decode at this one
    agree = None
    if a.agree_steps:
        wd.beat("agreement")
        prompts = _prompt_ids(ecfg.model_dir, log)
        reqs = [eng.new_request(group=0) for _ in prompts]
        toks = [[] for _ in prompts]
        tops = [[] for _ in prompts]
        for r, p, tk in zip(reqs, prompts, toks):
            nxt, _ = eng.prefill_step([(r, p)], C=AGREE_C)
            tk.append(int(nxt[0]))
        for s_ in range(a.agree_steps):
            eng._hold = []
            al = eng.state.allocs[0]
            for r in reqs:
                al.ensure_blocks(r, r.seq_len + 1)
                al.assert_writable(r, r.seq_len, r.seq_len + 1)
            rows_ = [(r, [r.next_tok]) for r in reqs]
            env = eng.run_regions(key, eng._decode_inputs(rows_, AGREE_B, 1, AGREE_C), keep=True)
            ids = eng._group_ids(eng._finish(env, "next_ids", B=AGREE_B, rows=AGREE_B, C=AGREE_C))[0]
            top = _top(eng, env, len(reqs))
            del env
            for b, r in enumerate(reqs):
                al.advance(r, [r.next_tok])
                r.next_tok = int(ids[b])
                toks[b].append(int(ids[b]))
                tops[b].append(top[b] if top is not None else None)
        for r in reqs:
            eng.release(r)
        agree = dict(gran=a.gran, prompts=[len(p) for p in prompts], tokens=toks, top=tops)
        if rank == 0:
            (out_dir / f"agree_{a.gran}.json").write_text(json.dumps(agree))
            log(f"[{a.gran}] agreement: {[t[:12] for t in toks]}")
        barrier()

    # extra sync variants (same NEFFs): after everything else, a queue-cap failure loses nothing
    for sync in a.sync_every:
        n_reg = len(eng.regions(key))
        if (n_reg - 1) // sync == (n_reg - 1) // eng.sync_every:
            continue  # the same waits as the default (block granularity: none either way)
        eng.sync_every = sync
        for B, C in shapes:
            tag = f"[{a.gran} B={B} C={C} sync={sync}]"
            wd.beat(f"timed {tag}")
            try:
                for i in range(a.warm):
                    step(B, C, i + 1)
                barrier()
                res, err = timed(B, C, a.iters), None
            except RuntimeError as e:
                res, err = {}, str(e)[:300]
            regs = eng.regions(key)
            row = dict(kind="decode_blocks", gran=a.gran, B=B, C=C, ok=err is None, error=err, sync_every=sync,
                       n_regions=len(regs), mid_step_waits=(len(regs) - 1) // sync, **res, num_blocks=ecfg.num_blocks)
            if rank == 0:
                with open(out_dir / "decode_blocks.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
                log(f"{tag} wall p50 {res.get('wall_ms_p50')} ms err {err}")
            if err:
                raise SystemExit(f"rank {rank}: {tag} failed: {err}")
    barrier()
    if rank == 0:
        (out_dir / f"head_{a.gran}.json").write_text(json.dumps(dict(head, host_end=host_memory())))
    log(f"[{a.gran}] done")


def _prompt_ids(model_dir: str, log) -> list[list[int]]:
    """PROMPTS in the Qwen chat format (non-thinking turn) through the checkpoint's tokenizer (fixed ids if it
    cannot load; the checkpoint's jinja template needs an extension tag the reference renderer lacks)."""
    try:
        from merlin.serving.qwen3_8_flash_next.reference.generate import load_tokenizer

        tok = load_tokenizer(model_dir)
        fmt = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return [tok.encode(fmt.format(p)).ids for p in PROMPTS]
    except Exception as e:  # noqa: BLE001
        log(f"tokenizer unavailable ({str(e)[:120]}): fixed token ids")
        return [[(7919 * (i + 1) + 104729 * j) % 200000 + 1000 for j in range(40 + 8 * i)] for i in range(len(PROMPTS))]


def compare_agreement(runs: dict) -> dict:
    """runs: granularity -> agree json. Per prompt, each granularity against the first (the reference): equal
    prefix, first divergence, the reference's top-1 / top-2 logit margin there (and its smallest margin over the
    compared steps), the largest top-1 logit difference before it when both runs have logits, and whether the
    reference's debug-head argmax matches its emitted tokens (a check of the margins' source)."""
    names = list(runs)
    ref = runs[names[0]]

    def top(run, p, i):  # token i >= 1 came from decode step i - 1 (token 0 from the prefill)
        return run["top"][p][i - 1] if i >= 1 else None

    out = {}
    for g in names[1:]:
        cur = runs[g]
        per = []
        for p, (ta, tb) in enumerate(zip(ref["tokens"], cur["tokens"])):
            n = min(len(ta), len(tb))
            d = next((i for i in range(n) if ta[i] != tb[i]), None)
            upto = n if d is None else d
            diffs = [abs(top(ref, p, i)[0][0] - top(cur, p, i)[0][0]) for i in range(1, upto)
                     if top(ref, p, i) and top(cur, p, i)]
            margins = [top(ref, p, i)[0][0] - top(ref, p, i)[1][0] for i in range(1, upto) if top(ref, p, i)]
            t = top(ref, p, d) if d is not None else None
            hits = [top(ref, p, i)[0][1] == ta[i] for i in range(1, len(ta)) if top(ref, p, i)]
            per.append(dict(prompt=p, compared=n, equal_prefix=upto, first_divergence=d,
                            ref_margin_there=round(t[0][0] - t[1][0], 4) if t else None,
                            ref_min_margin_before=round(min(margins), 4) if margins else None,
                            max_top1_logit_diff_before=round(max(diffs), 4) if diffs else None,
                            ref_argmax_matches=f"{sum(hits)}/{len(hits)}" if hits else None))
        out[f"{g}_vs_{names[0]}"] = dict(per_prompt=per, tokens_equal=sum(x["equal_prefix"] for x in per),
                                         tokens_compared=sum(x["compared"] for x in per))
    return out


def run_profile(a) -> int:
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES, comm_port, free_port, service_cores

    from .launch import spawn

    profile = PROFILES[a.profile]
    cores = service_cores(profile.world)
    os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{comm_port(cores[0])}"
    out_dir = Path(a.out_dir or os.environ.get("VIBESYS_ARTIFACTS_DIR") or "logs/engine/decode_blocks")
    out_dir.mkdir(parents=True, exist_ok=True)
    a.out_dir = str(out_dir.resolve())
    a.B = [int(x) for x in str(a.B).split(",")]
    a.C = [int(x) for x in str(a.C).split(",")]
    a.sync_every = [int(x) for x in a.sync_every.split(",") if x.strip()] if a.sync_every else []
    ks = kernel_sha()
    (out_dir / "kernels.json").write_text(json.dumps(ks, indent=1))
    print("NKI kernel SHA-256: " + json.dumps(ks), flush=True)
    print(f"decode bench of {a.profile}: {profile.world} ranks on cores {cores[0]}-{cores[-1]}, root comm "
          f"{os.environ['NEURON_RT_ROOT_COMM_ID']}, granularities {a.decode_granularity}, B {a.B} C {a.C}", flush=True)
    rc, runs = 0, {}
    for gran in a.decode_granularity.split(","):
        a.gran = gran
        t = time.time()
        r = spawn(profile_rank, cores, free_port(), a)
        print(f"decode bench [{gran}] {'ok' if r == 0 else f'FAILED (exit {r})'} after {time.time() - t:.0f}s",
              flush=True)
        rc |= r
        f = out_dir / f"agree_{gran}.json"
        if f.exists():
            runs[gran] = json.loads(f.read_text())
        time.sleep(5)  # the group's NRT root comm socket is closed before the next group binds it
    if len(runs) > 1:
        cmp_ = compare_agreement(runs)
        (out_dir / "agreement.json").write_text(json.dumps(cmp_, indent=1))
        print("AGREEMENT " + json.dumps(cmp_), flush=True)
    summary = [json.loads(x) for x in (out_dir / "decode_blocks.jsonl").read_text().splitlines()] \
        if (out_dir / "decode_blocks.jsonl").exists() else []
    for r in summary:
        if r.get("kind") == "warm_grid":
            print(f"WARMGRID {r['gran']:6s} shapes={r['shapes']} warm_s={r['warm_s']} failed={len(r['failed'])} "
                  f"hbm_peak_max={max(r['hbm_peak_max'].values(), default=None)} hbm_now_max={r['hbm_now_max']}",
                  flush=True)
            continue
        d = r.get("device") or {}
        print(f"SUMMARY {r['gran']:6s} B={r['B']:2d} C={r['C']:6d} sync={r.get('sync_every')} ok={r['ok']} "
              f"regions={r.get('n_regions')} wall_p50={r.get('wall_ms_p50')} device={d.get('step_device_ms')} "
              f"span={d.get('step_span_ms')} hbm_first={r.get('hbm_first_peak_max')} "
              f"hbm_steady={r.get('hbm_steady_peak_max')}", flush=True)
    return rc


def main():
    from .launch import spawn

    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", default="0-31")
    ap.add_argument("--port", type=int, default=29920)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--ep", type=int, default=32)
    ap.add_argument("--dp-mode", default="split")
    ap.add_argument("--moe-dispatch", default="all_gather", choices=["all_gather", "all_to_all"])
    ap.add_argument("--tp-collective", default="all_reduce", choices=["all_reduce", "reduce_scatter_all_gather"])
    ap.add_argument("--moe-a2a-cf", type=float, default=0.0)
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--granularity", default="layer")
    ap.add_argument("--B", default="1,16")
    ap.add_argument("--mtp-k", type=int, default=0)
    ap.add_argument("--pos", type=int, default=2500)
    ap.add_argument("--phase", default="decode", choices=["decode", "prefill"])
    ap.add_argument("--C", type=lambda x: x if "," in x else int(x), default=4096)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--prof", type=int, default=5)
    ap.add_argument("--out", default="logs/engine/full_decode_bench.jsonl")
    # serving-profile mode (module docstring); --B / --iters / --warm / --prof are shared, --C is a comma list
    ap.add_argument("--profile", default=None, help="serving profile, e.g. AGENTX_2CHIP (cores from the job)")
    ap.add_argument("--decode-granularity", default="layer,block", help="profile mode: one process group each")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--num-blocks", type=int, default=None)
    ap.add_argument("--sync-every", default="", help="profile mode: extra Engine.sync_every values to time")
    ap.add_argument("--agree-steps", type=int, default=64)
    ap.add_argument("--warm-grid", action="store_true", help="profile mode: warm the service's whole shape grid first")
    ap.add_argument("--stall", type=float, default=1800.0)
    ap.add_argument("--out-dir", default=None)
    if "--profile" in sys.argv:
        ap.set_defaults(B="8,16", C="16384,131072,262144", warm=3, iters=30, prof=5)
    a = ap.parse_args()
    if a.profile:
        raise SystemExit(run_profile(a))
    a.out = os.path.abspath(a.out)  # the ranks run in temp folders removed at exit (launch.py)
    lo, hi = (int(x) for x in a.cores.split("-"))
    raise SystemExit(spawn(main_rank, list(range(lo, hi + 1)), a.port, a))


if __name__ == "__main__":
    main()
