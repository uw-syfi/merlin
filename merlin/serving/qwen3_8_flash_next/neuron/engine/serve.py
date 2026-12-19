"""Minimal vLLM-like serving loop on the Flash-Next engine: request queue, admission by KV/state capacity,
chunked prefill under a per-step token budget mixed with decode, bucket padding, optional MTP speculation,
plus a load generator and a per-step / per-request timeline.

    scripts/slice_run.sh 63700 logs/engine/serve_x.log python -m flashnext.neuron.engine.serve \
        --cores 0-31 --tp 8 --ep 32 --dp-mode split --granularity layer --mtp-k 0 \
        --requests 64 --arrival fixed:0.05 --input fixed:2048 --output fixed:512 --name w64_2048_512

Scheduler (replicated on every rank; rank 0's clock decides arrivals, broadcast once per step over gloo):
  - arrivals -> FIFO waiting queue; a request is admitted to the attention-DP group with the fewest running
    requests if that group has a free slot group (k+1 slots), fewer than `max_num_seqs` running, and enough free
    KV blocks for prompt + max output + k+1 tokens (reserved at admission, so no preemption is ever needed).
  - each step, per group: every running request past its prompt decodes (L = k+1 rows each), then the oldest
    request still in prefill gets one chunk of min(remaining prompt, max_batch_tokens - decode rows, largest
    prefill bucket) tokens (skipped if < min_chunk). Groups run in lockstep (SPMD): the step's decode forward
    uses the max batch over groups (padded to a decode bucket), the prefill forward the max chunk (padded to a
    prefill bucket); idle groups run padded rows that write nothing.
  - an engine step = [decode forward (+ MTP catch-up / draft forwards)] then [prefill forward (+ MTP prefill)];
    either may be absent. Outputs ignore EOS (exact output lengths, like `ignore_eos`).
Timeline -> logs/engine/serve_<name>.jsonl: one header row (layout / knobs with the simulator's names), one row
per engine step (kind, tokens, batch, padded shapes, per-forward launch / wait / wall ms, device ms when the step
is inside the profiled window), one row per request (arrival, admit, first token, finish, TTFT, TPOT, ITLs), and
one summary row.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]


# ------------------------------------------------------------------------------------------ load generator
def parse_dist(spec: str):
    """fixed:N | uniform:A:B | normal:MEAN:STD[:MIN] | lognormal:MEDIAN:SIGMA[:MAX] -> sampler(rng) -> int."""
    kind, *p = spec.split(":")
    p = [float(x) for x in p]
    if kind == "fixed":
        return lambda rng: int(p[0])
    if kind == "uniform":
        return lambda rng: rng.randint(int(p[0]), int(p[1]))
    if kind == "normal":
        lo = p[2] if len(p) > 2 else 1
        return lambda rng: max(int(lo), int(round(rng.gauss(p[0], p[1]))))
    if kind == "lognormal":
        hi = p[2] if len(p) > 2 else 1e9
        return lambda rng: int(min(hi, max(1, round(p[0] * math.exp(rng.gauss(0, p[1]))))))
    raise ValueError(spec)


def make_workload(n: int, arrival: str, inp: str, out: str, seed: int):
    """arrival: fixed:<interval s> | poisson:<rate req/s> | burst (all at t=0)."""
    rng = random.Random(seed)
    fi, fo = parse_dist(inp), parse_dist(out)
    kind, *p = arrival.split(":")
    t, reqs = 0.0, []
    for i in range(n):
        if kind == "fixed":
            t = i * float(p[0])
        elif kind == "poisson":
            t += rng.expovariate(float(p[0])) if i else 0.0
        elif kind == "burst":
            t = 0.0
        else:
            raise ValueError(arrival)
        L = fi(rng)
        prompt = [rng.randrange(1000, 200000) for _ in range(L)]  # synthetic ids, no special tokens
        reqs.append(dict(rid=i, arrival=t, prompt=prompt, max_new=fo(rng)))
    return reqs


# ------------------------------------------------------------------------------------------ scheduler state
class Seq:
    def __init__(self, spec):
        self.rid = spec["rid"]
        self.arrival = spec["arrival"]
        self.prompt = spec["prompt"]
        self.max_new = spec["max_new"]
        self.req = None
        self.group = None
        self.done_prompt = 0
        self.out: list[int] = []
        self.tok_times: list[float] = []
        self.t_admit = self.t_first = self.t_finish = None
        self.reserved = 0
        self.accepted = 0
        self.drafted = 0

    @property
    def in_prefill(self):
        return self.done_prompt < len(self.prompt)


def broadcast_now(t0: float, rank: int) -> float:
    import torch
    import torch.distributed as dist

    x = torch.tensor([time.perf_counter() - t0 if rank == 0 else 0.0], dtype=torch.float64)
    dist.broadcast(x, 0)
    return float(x[0])


def main_rank(rank, world, a):
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier, logger

    from .config import DEFAULT_IMPLS, EngineConfig
    from .engine import Engine
    from .state import BLOCK

    log = logger(rank)
    ecfg = EngineConfig(
        layers=tuple(range(a.layers)), world=world, tp=a.tp, ep=a.ep, dp_mode=a.dp_mode, moe_dispatch=a.moe_dispatch, tp_collective=a.tp_collective, moe_a2a_cf=a.moe_a2a_cf, granularity=a.granularity,
        mtp_k=a.mtp_k, prefill_buckets=tuple(int(x) for x in a.prefill_buckets.split(",")),
        decode_buckets=tuple(int(x) for x in a.decode_buckets.split(",")),
        context_buckets=tuple(int(x) for x in a.context_buckets.split(",")),
        num_slots=a.num_slots, num_blocks=a.num_blocks)
    eng = Engine(ecfg, rank, world, log=log)
    G = eng.n_groups
    k = ecfg.mtp_k
    L = k + 1
    max_seqs = min(a.max_num_seqs, max(ecfg.decode_buckets))
    budget = a.max_batch_tokens
    work = make_workload(a.requests, a.arrival, a.input, a.output, a.seed)
    if a.replicas > 1:  # data-parallel engine replicas: replica i serves requests i, i+n, ... (absolute arrivals)
        work = [w for w in work if w["rid"] % a.replicas == a.replica]
    max_ctx = max(len(w["prompt"]) + w["max_new"] + L for w in work)
    assert max_ctx <= max(ecfg.context_buckets), (max_ctx, ecfg.context_buckets)

    # ---- warm-up: compile every step shape the run can produce (compile cache makes reruns fast)
    t_w = time.time()
    if a.warmup:
        shapes = []
        for T in ecfg.prefill_buckets:
            for C in ecfg.context_buckets:
                if C >= T and (C == ecfg.context_buckets[0] or C // 2 < max_ctx):
                    shapes.append(("prefill", T, C))
        for B in ecfg.decode_buckets:
            if B > max_seqs * 2 and B != ecfg.decode_buckets[0]:
                continue
            for C in ecfg.context_buckets:
                if C // 2 < max_ctx and C >= 2 * BLOCK:
                    shapes.append(("decode", B, C))
        if a.warmup_shapes:
            shapes = [tuple([s.split(":")[0]] + [int(x) for x in s.split(":")[1:]]) for s in a.warmup_shapes.split(",")]
        eng.warmup(shapes)
    barrier()
    warm_s = time.time() - t_w
    log(f"warm-up {warm_s:.0f}s")

    host = dict(loadavg=os.getloadavg(), hostname=os.uname().nodename)
    header = dict(
        type="header", name=a.name, time=time.strftime("%Y-%m-%dT%H:%M:%S"),
        model="Qwen3.8-Flash-Next", dtype="bf16", engine="flashnext-neuron toy engine (TorchNeuron lite, SDK 2.33)",
        # simulator knob names (qwen4_exp_neuron_bf16)
        attn_dp=ecfg.dp if ecfg.dp_mode == "split" else 1, attn_tp=ecfg.tp, gdn_tp=ecfg.tp, moe_ep=ecfg.ep,
        moe_tp=world // ecfg.ep, region_granularity={"op": "per_op"}.get(ecfg.granularity, ecfg.granularity),
        prefill_buckets=list(ecfg.prefill_buckets), decode_buckets=list(ecfg.decode_buckets),
        context_buckets=list(ecfg.context_buckets), max_batch_tokens=budget, draft_tokens=k,
        tp_collective=ecfg.tp_collective,
        moe_dispatch=(ecfg.moe_dispatch if ecfg.dp_mode == "split" and ecfg.dp > 1 else "all_reduce"),
        moe_a2a_cf=ecfg.moe_a2a_cf,
        ple_table_shards=world, impls=dict(ecfg.impls), impls_default=DEFAULT_IMPLS == ecfg.impls,
        # engine specifics
        world=world, cores=a.cores, dp_mode=ecfg.dp_mode, layers=len(ecfg.layers), max_num_seqs_per_group=max_seqs,
        min_chunk=a.min_chunk, num_slots=ecfg.num_slots, num_blocks=ecfg.num_blocks, kv_block=BLOCK,
        exec_barrier=os.environ.get("NEURON_RT_DISABLE_EXECUTION_BARRIER") != "1",
        prefill_per_group_per_step=1, step_structure="decode forward (+MTP) then prefill forward (+MTP)",
        workload=dict(requests=a.requests, arrival=a.arrival, input=a.input, output=a.output, seed=a.seed,
                      ignore_eos=True, arrival_time_unit="absolute seconds from run start (no rate scaling)",
                      replica=a.replica, replicas=a.replicas, served_here=len(work)),
        weights_gib_per_rank=eng.weight_bytes / 2**30, pools_gib_per_rank=eng.pool_bytes / 2**30,
        warmup_s=warm_s, host=host, profile_window=a.profile_window)
    rows = [header]

    seqs = [Seq(w) for w in work]
    waiting: list[Seq] = []
    running: list[list[Seq]] = [[] for _ in range(G)]
    finished: list[Seq] = []
    reserved = [0] * G
    cap_blocks = ecfg.num_blocks - 1
    nxt_arr = 0
    prof_lo, prof_hi = (int(x) for x in a.profile_window.split(":")) if a.profile_window else (-1, -1)
    prof_dir, prof_steps = None, []
    runtime_prof = None

    barrier()
    if a.replicas > 1 and rank == 0:
        # start all replicas on the same wall-clock instant (file rendezvous in --sync-dir)
        sd = Path(a.sync_dir)
        sd.mkdir(parents=True, exist_ok=True)
        (sd / f"ready_{a.replica}").write_text(str(time.time()))
        while len(list(sd.glob("ready_*"))) < a.replicas:
            time.sleep(0.05)
        t_start = max(float(p.read_text()) for p in sd.glob("ready_*")) + 2.0
        while time.time() < t_start:
            time.sleep(0.001)
        header["replica_start_unix"] = t_start
    barrier()
    t0 = time.perf_counter()
    step = 0
    eng.launches = 0
    while len(finished) < len(seqs):
        ts = time.perf_counter()
        now = broadcast_now(t0, rank)
        while nxt_arr < len(seqs) and seqs[nxt_arr].arrival <= now:
            waiting.append(seqs[nxt_arr])
            nxt_arr += 1
        # ---- admission (FIFO, least-loaded group with capacity)
        while waiting:
            s = waiting[0]
            need = -(-(len(s.prompt) + s.max_new + L) // BLOCK)
            cands = [g for g in range(G) if len(running[g]) < max_seqs and reserved[g] + need <= cap_blocks
                     and len(eng.alloc(g).free_slots) >= ecfg.slots_per_request]
            if not cands:
                break
            g = min(cands, key=lambda x: (len(running[x]), x))
            waiting.pop(0)
            s.group, s.reserved, s.t_admit = g, need, now
            reserved[g] += need
            s.req = eng.new_request(group=g, rid=s.rid)
            running[g].append(s)
        # ---- step composition
        dec = [[s for s in running[g] if not s.in_prefill] for g in range(G)]
        items, follow, pre_seq = [], [], []
        for g in range(G):
            left = budget - len(dec[g]) * L
            p = next((s for s in running[g] if s.in_prefill), None)
            c = 0
            if p is not None:
                c = min(len(p.prompt) - p.done_prompt, left, max(ecfg.prefill_buckets))
            if p is None or c < min(a.min_chunk, len(p.prompt) - p.done_prompt):
                items.append(None), follow.append(None), pre_seq.append(None)
                continue
            part = p.prompt[p.done_prompt : p.done_prompt + c]
            end = p.done_prompt + c
            items.append((p.req, part))
            follow.append(p.prompt[end] if end < len(p.prompt) else None)
            pre_seq.append(p)
        if not any(dec) and not any(it is not None for it in items):
            # nothing runnable: idle until the next arrival
            time.sleep(0.001)
            continue
        sched_ms = (time.perf_counter() - ts) * 1e3
        if rank == 0 and step == prof_lo:
            prof_dir = Path(os.environ.get("TMPDIR", "/tmp")) / f"serve_prof_{a.name}_{int(time.time())}"
            prof_dir.mkdir(parents=True, exist_ok=True)
            runtime_prof = torch.classes.neuron.Runtime()
            runtime_prof.start_profiling(str(prof_dir), ["system_profile"], [0], None, None)
        launches0 = eng.launches
        eng.forwards = []
        t_exec = time.perf_counter()
        emitted = {}
        if any(dec):
            res = eng.decode_step([[s.req for s in d] for d in dec])
            tdec = time.perf_counter() - t0
            for g in range(G):
                for s, toks in zip(dec[g], res[g]):
                    emitted[s.rid] = (s, toks, tdec)
        if any(it is not None for it in items):
            nxt, _ = eng.prefill_step(items, follow)
            tpre = time.perf_counter() - t0
            for g, s in enumerate(pre_seq):
                if s is None:
                    continue
                s.done_prompt += len(items[g][1])
                if not s.in_prefill:
                    emitted[s.rid] = (s, [nxt[g]], tpre)
        t_end = time.perf_counter()
        for s, toks, tt in emitted.values():
            toks = toks[: s.max_new - len(s.out)]
            if not s.out:
                s.t_first = tt
            s.out.extend(toks)
            s.tok_times.extend([tt] * len(toks))
            if len(s.out) >= s.max_new:
                s.t_finish = tt
                running[s.group].remove(s)
                reserved[s.group] -= s.reserved
                eng.release(s.req)
                finished.append(s)
        if rank == 0 and step == prof_hi and runtime_prof is not None:
            runtime_prof.stop_profiling()
            runtime_prof = None
        # ---- timeline row
        n_dec = [len(d) for d in dec]
        n_pre = [len(it[1]) if it is not None else 0 for it in items]
        fw = eng.forwards
        row = dict(
            type="step", step=step, t_start_s=ts - t0, t_end_s=t_end - t0, wall_ms=(t_end - ts) * 1e3,
            exec_ms=(t_end - t_exec) * 1e3, sched_ms=sched_ms,
            kind=("mixed" if any(n_dec) and any(n_pre) else "decode" if any(n_dec) else "prefill"),
            decode_reqs=n_dec, prefill_tokens=n_pre, decode_rows=sum(n_dec) * L, real_tokens=sum(n_dec) * L + sum(n_pre),
            decode_B=next((f["B"] for f in fw if f["phase"] == "decode"), 0), L=L,
            prefill_T=next((f["T"] for f in fw if f["phase"] == "prefill"), 0),
            C=max((f.get("C", 0) for f in fw), default=0),
            padded_tokens=G * sum(f["rows"] for f in fw if f["phase"] in ("decode", "prefill")),
            emitted=sum(len(v[1]) for v in emitted.values()), running=[len(r) for r in running],
            waiting=len(waiting), launches=eng.launches - launches0, forwards=fw,
            profiled=prof_lo <= step <= prof_hi)
        rows.append(row)
        if rank == 0 and (step % a.log_every == 0):
            log(f"step {step} t={t_end - t0:.2f}s {row['kind']} dec={n_dec} pre={n_pre} B={row['decode_B']} "
                f"T={row['prefill_T']} C={row['C']} wall={row['wall_ms']:.1f}ms done={len(finished)}/{len(seqs)}")
        step += 1
    total_s = time.perf_counter() - t0
    if runtime_prof is not None:
        runtime_prof.stop_profiling()
    barrier()

    # ---- device time of the profiled window (rank 0): attribute executions to steps by launch counts
    if rank == 0 and prof_dir is not None:
        try:
            from .profile import export_executions

            ex = export_executions(prof_dir)
            steps_p = [r for r in rows if r.get("type") == "step" and r["profiled"]]
            need = sum(r["launches"] for r in steps_p)
            i = 0
            ok = len(ex) == need
            for r in steps_p:
                chunk = ex[i : i + r["launches"]]
                i += r["launches"]
                if ok and chunk:
                    r["device_ms"] = sum(b for _, _, b, _ in chunk)
                    r["device_span_ms"] = chunk[-1][1] - chunk[0][0]
            header["profile_result"] = dict(executions=len(ex), expected=need, ok=ok)
        except Exception as e:  # noqa: BLE001
            header["profile_result"] = dict(error=str(e)[:300])

    # ---- request rows + summary
    reqrows = []
    for s in seqs:
        itl = [b - a_ for a_, b in zip(s.tok_times, s.tok_times[1:])]
        n = len(s.out)
        reqrows.append(dict(
            type="request", rid=s.rid, group=s.group, arrival_s=s.arrival, admit_s=s.t_admit, first_token_s=s.t_first,
            finish_s=s.t_finish, prompt_len=len(s.prompt), output_len=n, ttft_ms=(s.t_first - s.arrival) * 1e3,
            tpot_ms=((s.t_finish - s.t_first) / (n - 1) * 1e3) if n > 1 else None,
            e2e_ms=(s.t_finish - s.arrival) * 1e3, itl_ms=[x * 1e3 for x in itl]))
    ttft = [r["ttft_ms"] for r in reqrows]
    tpot = [r["tpot_ms"] for r in reqrows if r["tpot_ms"] is not None]
    itl_all = [x for r in reqrows for x in r["itl_ms"]]
    steps_r = [r for r in rows if r.get("type") == "step"]
    out_tok = sum(r["output_len"] for r in reqrows)
    in_tok = sum(r["prompt_len"] for r in reqrows)

    def pct(v, q):
        v = sorted(v)
        return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))] if v else None

    summ = dict(
        type="summary", name=a.name, duration_s=total_s, requests=len(seqs), output_tokens=out_tok, input_tokens=in_tok,
        output_tok_per_s=out_tok / total_s, total_tok_per_s=(out_tok + in_tok) / total_s, req_per_s=len(seqs) / total_s,
        ttft_ms_mean=statistics.mean(ttft), ttft_ms_p50=pct(ttft, 0.5), ttft_ms_p90=pct(ttft, 0.9),
        ttft_ms_p99=pct(ttft, 0.99), tpot_ms_mean=statistics.mean(tpot) if tpot else None,
        tpot_ms_p50=pct(tpot, 0.5), tpot_ms_p90=pct(tpot, 0.9), itl_ms_p50=pct(itl_all, 0.5),
        itl_ms_p90=pct(itl_all, 0.9), itl_ms_p99=pct(itl_all, 0.99), steps=len(steps_r),
        step_kinds={kk: sum(r["kind"] == kk for r in steps_r) for kk in ("decode", "prefill", "mixed")},
        decode_step_wall_ms_p50=pct([r["wall_ms"] for r in steps_r if r["kind"] == "decode"], 0.5),
        mtp=dict(eng.stats, acceptance=(eng.stats["accepted"] / eng.stats["drafted"]) if eng.stats["drafted"] else None,
                 tokens_per_verify=(1 + eng.stats["accepted"] / eng.stats["verify_rows"]) if eng.stats["verify_rows"]
                 else None),
        host_loadavg_end=os.getloadavg())
    if rank == 0:
        out = Path(a.out or ROOT / f"logs/engine/serve_{a.name}.jsonl")
        with open(out, "w") as f:
            for r in rows + reqrows + [summ]:
                f.write(json.dumps(r) + "\n")
        log("SUMMARY " + json.dumps({kk: (round(v, 2) if isinstance(v, float) else v) for kk, v in summ.items()}))
    barrier()


def main():
    from .launch import spawn

    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", default="0-31")
    ap.add_argument("--port", type=int, default=29900)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--ep", type=int, default=32)
    ap.add_argument("--dp-mode", default="split")
    ap.add_argument("--moe-dispatch", default="all_gather", choices=["all_gather", "all_to_all"])
    ap.add_argument("--tp-collective", default="all_reduce", choices=["all_reduce", "reduce_scatter_all_gather"])
    ap.add_argument("--moe-a2a-cf", type=float, default=0.0)
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--granularity", default="layer")
    ap.add_argument("--mtp-k", type=int, default=0)
    ap.add_argument("--prefill-buckets", default="128,512,2048")
    ap.add_argument("--decode-buckets", default="1,2,4,8,16")
    ap.add_argument("--context-buckets", default="2048,4096")
    ap.add_argument("--num-slots", type=int, default=72)
    ap.add_argument("--num-blocks", type=int, default=2048)
    ap.add_argument("--max-num-seqs", type=int, default=16, help="per attention-DP group")
    ap.add_argument("--max-batch-tokens", type=int, default=2048, help="per group per step (decode rows + chunk)")
    ap.add_argument("--min-chunk", type=int, default=64)
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--arrival", default="fixed:0.05")
    ap.add_argument("--input", default="fixed:2048")
    ap.add_argument("--output", default="fixed:512")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--warmup-shapes", default="", help="phase:n:C[,...] overrides the automatic list")
    ap.add_argument("--profile-window", default="", help="steps lo:hi profiled on rank 0 (device ms per step)")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--name", default="run")
    ap.add_argument("--replica", type=int, default=0)
    ap.add_argument("--replicas", type=int, default=1)
    ap.add_argument("--sync-dir", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.out:
        a.out = os.path.abspath(a.out)  # the ranks run in temp folders removed at exit (launch.py)
    lo, hi = (int(x) for x in a.cores.split("-"))
    raise SystemExit(spawn(main_rank, list(range(lo, hi + 1)), a.port, a))


if __name__ == "__main__":
    main()
