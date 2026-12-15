"""Plan 70 job 3: the served P/D prefill step with plan 70's chunk QSA front and back (qsa_front / qsa_back "chunk")
against the served window front and back, on PD_PREFILL_4C_MTP (Job D's prefill engine: 16 ranks, TP4 x DP4, EP16,
kv_shards 2, 4 x 512-row windows per chip, the MTP window step after every step), a --gpus 16 command job:

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_pd_chunk_step

One process group per arm (`ARMS`: S Job E's window front and back (qsa_front "kv_once", qsa_back "window": the
profile's FLASHNEXT_QSA_CHUNK=0 set), C = S + qsa_front "chunk" + qsa_back "chunk" (the profile's default since plan
70's j272), both pinned so either default measures the same two arms), one after the other, each under
bench_pd_prefill's watchdog with a deadline, every rank in a fresh temp working directory:
1. construct at "layer" granularity (the served one) with context buckets --ctxs: the engine's start-up self-tests,
   C's chunk_back_self_test (bitwise against the window back, then an 8-run repeat) and front_pd_self_test (strict)
   among them; a failure raises (the arm's S1 error: a KILL line);
2. warm-up of every bucket, then one real-text session per chip to the largest context, with a state snapshot at each
   context's fork depth;
3. per context, ascending: the quiet homogeneous step (one 2048-token segment per chip ending at the context, nothing
   else in flight) profiled under every rank's NRT system profile (system_profile only: bench_pd_prefill.
   _profiled_steps, --reps synced then --reps queued), then --onset-runs identical steps holding every layer's output
   streams (a SHA-256 per layer and rank: the run-to-run first-difference onsets, and S against C), then the windows'
   last-row logits;
4. at --op-ctx, the same engine regrouped at "op" granularity (each stage its own region: the chunk front's proj /
   scores / select, the window front's per-window stages), --op-reps steps profiled, if the group is inside its time
   budget (all ranks agree).
Parent: bench_pd_prefill.analyze_rank per rank and profile; summary.json holds per context and arm the step's wall,
device busy and queued period, C - S, the QSA layers' attention regions, the saving weighted by FINAL-2's bucket mix
against plan 70's frozen prediction (GO / KILL lines), the op split per QSA stage, the onsets and the logits compare.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

from . import bench_pd_prefill as PP
from .probe_2chip.common import (CORES_PER_CHIP, chip_layout, env_meta, fresh_tmp, job_cores, main_guard, out_dir,
                                 spawn_watched)

PROFILE = "PD_PREFILL_4C_MTP"
ARMS = {"S": {"qsa_front": "kv_once", "qsa_back": "window"}, "C": {"qsa_front": "chunk", "qsa_back": "chunk"}}
# FINAL-2's prefill steps by context bucket (16k is not measured here: counted at 0 saving, as in the prediction)
MIX = {16384: 0.009, 65536: 0.162, 131072: 0.372, 262144: 0.458}
# plan 70's frozen prediction (ms saved per step): j265's per-layer savings x 13 QSA layers (12 + MTP), unscaled;
# at the mix -65 unscaled, -57 central (plan pricing scale 0.88), band -52 to -68
PRED_STEP = {65536: 49.0, 131072: 55.4, 262144: 79.8}
PRED_MIX = dict(unscaled=65.0, central=57.0, lo=52.0, hi=68.0)
GO_MS, KILL_MS = 45.0, 30.0
FINALS = ("next_ids", "mtp.next_ids")


# ------------------------------------------------------------------------------------------- pure helpers
def digest(t) -> str:
    """SHA-256 (32 hex) of a tensor's bytes on the host (bf16 / fp16 / fp8 viewed as integers)."""
    import torch

    x = t.detach().cpu().contiguous()
    if x.dtype in (torch.bfloat16, torch.float16):
        x = x.view(torch.int16)
    elif x.is_floating_point() and x.element_size() == 1:
        x = x.view(torch.uint8)
    return hashlib.sha256(x.numpy().tobytes()).hexdigest()[:32]


def first_diff(a: list, b: list, names: list):
    """The first name (in step order) whose digests differ between runs a and b; None: bitwise equal."""
    for n, x, y in zip(names, a, b):
        if x != y:
            return n
    return None


def onset_counts(onsets) -> dict:
    """{onset name or "equal": count} over a list of first_diff results."""
    out = {}
    for o in onsets:
        out[o or "equal"] = out.get(o or "equal", 0) + 1
    return out


def stream_names(stages) -> list:
    """The step's per-layer output streams (`L{i}.out`) in step order."""
    return list(dict.fromkeys(w for s in stages for w in s.writes if re.fullmatch(r"L\d+\.out", w)))


def qsa_stage_key(name: str, layers) -> str | None:
    """An op region's QSA stage ("qsa_proj", "qsa_scores", "qsa_select", "qsa_kv", "qsa_back_h0", ...; a window
    stage's ".w{w}" dropped) when it is a QSA layer's front / back stage, else None."""
    L, _, rest = name.partition(".")
    if L not in layers or not rest.startswith("qsa"):
        return None
    return re.sub(r"\.w\d+$", "", rest)


def mix_saving(delta: dict) -> float:
    """FINAL-2's mix over the measured buckets: sum of MIX[C] x (S - C) ms (unmeasured buckets at 0)."""
    return sum(MIX.get(int(c), 0.0) * d for c, d in delta.items() if d is not None)


def verdict(saving_mix: float | None, self_tests_ok: bool, complete: bool = True) -> str:
    """Plan 70's frozen lines: KILL on a self-test failure or < 30 ms saved at the mix, GO at >= 45 ms."""
    if not self_tests_ok:
        return "KILL (self-test failure)"
    if saving_mix is None or not complete:
        return "no verdict (not every bucket's step pair measured)"
    if saving_mix >= GO_MS:
        return "GO"
    if saving_mix < KILL_MS:
        return "KILL (< 30 ms saved at the mix)"
    return "between GO and KILL"


# ------------------------------------------------------------------------------------------- rank
def _agree(flag: bool) -> bool:
    """Every rank's flag ANDed (a CPU all_reduce over the gloo world group)."""
    import torch
    import torch.distributed as dist

    t = torch.tensor([1.0 if flag else 0.0])
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item() > 0.5)


def _forks(eng, pack, sess, snaps, d: int, T: int):
    """One 2048-token segment per chip from depth d (bench_pd_prefill._attrib_steps' fork): requests, windows."""
    from types import SimpleNamespace

    rs, wins = [], []
    for g in range(eng.n_groups):
        r = eng.new_request(group=g, prefix=SimpleNamespace(
            depth=d, blocks=list(sess[g].blocks[:d // 32]), slot=snaps[g][d],
            ngram_ctx=pack["sessions"][g][max(0, d - 2):d]))
        rs.append(r)
        toks = pack["sessions"][g][r.seq_len:r.seq_len + T]
        wins.append([(r, toks[k:k + eng.window]) for k in range(0, T, eng.window)])
    return rs, wins


def _onset_runs(eng, fork, C: int, runs: int, names: list, T: int, W: int, out: Path, tag: str):
    """runs identical steps holding every layer's streams, each on FRESH forks (fork() -> (requests, windows): the
    snapshot's state copied to a new slot; j272: a repeat on the same forks with advance False starts from the GDN /
    conv state the previous run left in the slot, so every pair differed at L0.out): per run the digests of `names`
    (FINALS last) and the next ids; run 0's windows' last-row logits saved by the group's TP rank 0."""
    import torch

    hold = tuple(n for n in names if n not in FINALS)
    digs, ids = [], []
    for k in range(runs):
        rs, wins = fork()
        try:
            o, env = eng.prefill_windows(wins, C=C, advance=False, hold=hold)
            digs.append([digest(env[n]) if n in env else None for n in names])
            ids.append([list(x) for x in o])
            if k == 0:
                lg = PP.rows_logits(eng, env, [w * eng.window + eng.window - 1 for w in range(W)], T)
                if eng.tp_rank == 0:
                    torch.save(dict(group=eng.own, ids=list(o[eng.own]), logits=lg.to(torch.bfloat16)),
                               out / f"pd_{tag}_out_g{eng.own}.pt")
            del env
        finally:
            for r in rs:
                eng.release(r)
    return dict(names=names, digests=digs, ids=ids, fresh_forks=True,
                vs_run0=[first_diff(digs[0], d, names) for d in digs[1:]])


def rebuild_at(eng, g: str) -> None:
    """Every forward's stage list rebuilt at granularity g, as an engine constructed at g has it (j272: a stage list
    built at "layer" and only regrouped at "op" keeps each QSA front one stage; program._Builder.front_split, the
    window / chunk front's proj / scores / select stages, is decided when the list is built)."""
    eng.set_granularity(g, g)
    for c in (eng._stages, eng._region_cache, eng._release, eng._templates):
        c.clear()


def step_rank(rank: int, world: int, a) -> None:
    arm = a.arm
    os.chdir(fresh_tmp(f"p70{arm}_r{rank}_"))
    prog_ = PP.Progress(Path(a.hb_dir) / f"pd_{arm}", rank)
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine.dryrun import HbmPeak, detect_core

    dev = rt.device(0)
    core = detect_core(dev, rank, world, PP._barrier)
    hbm = HbmPeak(core) if core is not None else None
    eng = _construct(rank, world, a, prog_, hbm)
    _arm_steps(eng, json.loads((Path(a.work) / "pack.json").read_text()), a, rank, prog_, hbm)


def _construct(rank, world, a, prog_, hbm):
    """The arm's engine (PROFILE + ARMS[arm], context buckets a.ctxs, "layer" granularity): its start-up self-tests'
    log lines kept in the rank row; a construction error (a failed self-test) written as the row's s1_error."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    arm, out = a.arm, Path(a.out)
    fname = out / f"pd_{arm}_rank{rank}.json"
    tests = []

    def log(*args):
        s = " ".join(str(x) for x in args)
        print(f"[rank {rank}]", s, flush=True)
        if "self-test" in s:
            tests.append(s[:8000])

    row = dict(rank=rank, arm=arm, ctxs=a.ctxs, core=a.cores[rank], chip=a.cores[rank] // CORES_PER_CHIP,
               self_tests=tests)
    a._row = row
    if a.cores[rank] // CORES_PER_CHIP != a.cores[4 * (rank // 4)] // CORES_PER_CHIP:
        raise SystemExit(f"rank {rank}: core {a.cores[rank]} is not on its TP group's chip")
    kw = dict(PROFILES[PROFILE].engine_kwargs(), model_dir=a.model_dir, context_buckets=tuple(a.ctxs),
              granularity="layer")
    kw["impls"] = dict(kw["impls"], **ARMS[arm])
    prog_(f"p70 {arm}: construct + start-up self-tests")
    t0 = time.time()
    try:
        eng = Engine(EngineConfig(**kw), rank, world, log=log)
    except Exception as e:  # noqa: BLE001 - S1: report and stop
        row["s1_error"] = f"{type(e).__name__}: {str(e)[:3000]}"
        fname.write_text(json.dumps(row, default=str))
        raise
    eng.progress = prog_.region
    row.update(construct_s=round(time.time() - t0, 1), s1="pass", impls=dict(eng.ecfg.impls),
               weight_bytes=eng.weight_bytes, esplit_pd_self_test=getattr(eng, "esplit_pd_self_test", None))
    if hbm is not None:
        row["hbm_constructed"] = hbm.take()
    fname.write_text(json.dumps(row, default=str))
    return eng


def _arm_steps(eng, pack, a, rank, prog_, hbm) -> None:
    """Warm-up, sessions, then per context the profiled quiet step, the onset runs and the logits; the op split at
    a.op_ctx. The rank row is rewritten after every phase (a deadline kill keeps what is done)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.profile import export_executions

    arm, out, row = a.arm, Path(a.out), a._row
    fname = out / f"pd_{arm}_rank{rank}.json"
    fails = row.setdefault("fails", [])
    timing, profs, onsets = row.setdefault("timing", {}), row.setdefault("profiles", {}), row.setdefault("onsets", {})

    def save(phase):
        row["phase"] = phase
        if hbm is not None:
            pk = hbm.take()
            row["hbm_peak_bytes"] = max(row.get("hbm_peak_bytes", 0), pk[0])
            if row["hbm_peak_bytes"] > PP.HBM_KILL and not any(f.startswith("HBM") for f in fails):
                fails.append(f"HBM peak {row['hbm_peak_bytes'] / 1e9:.2f} GB > 24.6 GB")
        fname.write_text(json.dumps(row, default=str))

    T, G = max(eng.ecfg.prefill_buckets), eng.n_groups
    W = T // eng.window
    row["qsa_layers"] = sorted(k.split(".", 1)[1] for k in eng.state.pools if k.startswith("qsa_cache."))
    for C in a.ctxs:
        prog_(f"p70 {arm}: warm-up {C} (layer)")
        t0 = time.time()
        eng.warmup([("prefill", T, C)])
        row[f"warmup_layer_{C}_s"] = round(time.time() - t0, 1)
    save("warm")
    PP._barrier()

    # one real-text session per chip to the largest fork depth, a state snapshot at every context's fork depth
    prog_(f"p70 {arm}: sessions")
    t0 = time.time()
    sess = {g: eng.new_request(group=g) for g in range(G)}
    ds = {C: (C - T) // T * T for C in a.ctxs}
    snaps = {g: {} for g in range(G)}
    for s in range(0, max(ds.values()), T):
        wins = [[(sess[g], pack["sessions"][g][s + w * eng.window:s + (w + 1) * eng.window]) for w in range(W)]
                for g in range(G)]
        eng.prefill_windows(wins)
        if s + T in ds.values():
            for g in range(G):
                snaps[g][s + T] = eng.snapshot(sess[g])
    row["sessions_s"] = round(time.time() - t0, 1)
    save("sessions")
    PP._barrier()

    def export(k):
        p = profs.get(k)
        if p is None or "executions" in p:
            return
        try:
            p["executions"] = export_executions(p["root"])
        except Exception as e:  # noqa: BLE001
            p["export_error"] = f"{type(e).__name__}: {str(e)[:300]}"

    prof_root = Path(fresh_tmp(f"p70{arm}prof_r{rank}_"))
    for C in sorted(a.ctxs):
        tag = f"{arm}{C // 1024}k"

        def fork(C=C):
            return _forks(eng, pack, sess, snaps, ds[C], T)

        rs, wins = fork()
        key = f"layer_{C}"
        prog_(f"p70 {tag}: quiet step (layer)")
        timing[key], profs[key] = PP._profiled_steps(eng, wins, C, a.reps, prof_root / key, prog_)
        for r in rs:  # the onset runs take fresh forks (one fork's blocks live at a time)
            eng.release(r)
        PP._barrier()
        prog_(f"p70 {tag}: onset runs")
        try:
            names = stream_names(eng.stage_list(eng.prefill_key(C))) + list(FINALS)
            onsets[str(C)] = _onset_runs(eng, fork, C, a.onset_runs, names, T, W, out, tag)
        except Exception as e:  # noqa: BLE001 - the timing stands on its own
            onsets[str(C)] = dict(error=f"{type(e).__name__}: {str(e)[:500]}")
            fails.append(f"{tag} onset runs raised: {onsets[str(C)]['error'][:200]}")
        prog_(f"p70 {tag}: profile export (layer)")
        export(key)
        save(f"layer {C}")  # kept if the op phase below runs into the group's deadline
        PP._barrier()
        if C == a.op_ctx and arm in a.op_arms:
            go = _agree(time.time() - a.group_t0 < a.op_by_s)
            row["op_ran"] = go
            if go:
                rs = []
                try:
                    prog_(f"p70 {tag}: warm-up (op)")
                    rebuild_at(eng, "op")
                    t0 = time.time()
                    eng.warmup([("prefill", T, C)])
                    row[f"warmup_op_{C}_s"] = round(time.time() - t0, 1)
                    row["op_stage_kinds"] = sorted({k for s in eng.stage_list(eng.prefill_key(C)) for k in [s.kind]})
                    PP._barrier()
                    prog_(f"p70 {tag}: quiet step (op)")
                    rs, wins = fork()
                    timing[f"op_{C}"], profs[f"op_{C}"] = PP._profiled_steps(eng, wins, C, a.op_reps,
                                                                             prof_root / f"op_{C}", prog_)
                except Exception as e:  # noqa: BLE001 - the layer steps stand on their own
                    row["op_error"] = f"{type(e).__name__}: {str(e)[:500]}"
                    fails.append(f"{tag} op step raised: {row['op_error'][:200]}")
                for r in rs:
                    eng.release(r)
                PP._barrier()
        export(f"op_{C}")
        save(f"done {C}")
        PP._barrier()
    for r in sess.values():
        eng.release(r)
    save("done")
    PP._barrier()
    prog_(f"p70 {arm}: done")


# ------------------------------------------------------------------------------------------- parent
def _ranks(out: Path, arm: str, world: int) -> list:
    return [json.loads(f.read_text()) if (f := out / f"pd_{arm}_rank{r}.json").is_file() else None
            for r in range(world)]


def _step_table(have: list, key: str) -> dict:
    """One profiled section over the ranks (bench_pd_prefill.analyze_rank): medians, and the per-rank region ms."""
    per = {d["rank"]: PP.analyze_rank(d, key) for d in have if key in (d.get("profiles") or {})}
    ok = {r: v for r, v in per.items() if "error" not in v}
    e = dict(ranks_ok=len(ok), problems={r: v["error"] for r, v in per.items() if "error" in v})
    if not ok:
        return e
    med = PP._med
    p0 = next(d for d in have if d["rank"] == min(ok))["profiles"][key]
    e.update(wall_ms_med=med([v["sync"]["wall_ms"] for v in ok.values()]),
             wall_ms_max=max(v["sync"]["wall_ms"] for v in ok.values()),
             busy_ms_med=med([v["sync"]["busy_ms"] for v in ok.values()]),
             busy_ms_max=max(v["sync"]["busy_ms"] for v in ok.values()),
             span_ms_med=med([v["sync"]["span_ms"] for v in ok.values()]),
             wall_minus_busy_ms_med=med([v["sync"]["wall_minus_busy_ms"] for v in ok.values()]),
             gaps_sum_ms_med=med([v["sync"]["gaps_sum_ms"] for v in ok.values()]),
             queued_device_period_ms_med=med([v["queued"]["device_period_ms"] for v in ok.values()]),
             queued_wall_ms_per_step=med([v["queued"]["host_wall_per_step_ms"] for v in ok.values()]),
             n_regions=len(p0["region_names"]))
    e["_names"], e["_kinds"] = p0["region_names"], p0["region_kinds"]
    e["_rms"] = {r: v["sync"]["region_ms"] for r, v in ok.items()}
    return e


def _qsa_attn(e: dict, layers) -> float | None:
    """Layer granularity: per rank the sum over the QSA layers' non-MoE regions (attention, mixes), median."""
    if "_names" not in e:
        return None
    idx = [k for k, n in enumerate(e["_names"]) if n.split(".")[0] in layers and ".moe." not in n]
    return PP._med([sum(v[k] for k in idx) for v in e["_rms"].values()])


def _op_split(e: dict, layers) -> dict | None:
    """Op granularity: per QSA stage key (qsa_stage_key) and per term (region_term), each rank's sum, median / min /
    max over ranks; per_layer = median / the QSA layer count."""
    if "_names" not in e:
        return None
    keys = [qsa_stage_key(n, layers) for n in e["_names"]]
    terms = ["qsa_front.kv" if list(k) == ["qsa_kv"] else PP.region_term(n, k)
             for n, k in zip(e["_names"], e["_kinds"])]
    out = {}
    for lab, ks in (("stage", keys), ("term", terms)):
        tab = {}
        for t in dict.fromkeys(x for x in ks if x):
            xs = [sum(v[k] for k, x in enumerate(ks) if x == t) for v in e["_rms"].values()]
            tab[t] = dict(med=PP._med(xs), min=min(xs), max=max(xs), n_regions=ks.count(t),
                          per_layer_med=PP._med(xs) / max(len(layers), 1) if lab == "stage" else None)
        out[lab] = tab
    return out


def summarize(out: Path, a, rcs: dict, world: int = 16) -> dict:
    S = dict(env=env_meta(), args={k: v for k, v in vars(a).items() if not k.startswith("_")}, rc=rcs,
             prediction=dict(step_ms_saved=PRED_STEP, mix=MIX, mix_ms_saved=PRED_MIX, go_ms=GO_MS, kill_ms=KILL_MS),
             arms={}, fails=[])
    rows = {arm: _ranks(out, arm, world) for arm in rcs}
    tabs = {}
    for arm, ranks in rows.items():
        have = [d for d in ranks if d]
        layers = next((d["qsa_layers"] for d in have if d.get("qsa_layers")), [])
        A = dict(ranks=len(have), s1_errors=[(d["rank"], d["s1_error"]) for d in have if d.get("s1_error")],
                 not_done=[d["rank"] for d in have if d.get("phase") != "done"],
                 phases=sorted({d.get("phase") for d in have}, key=str),
                 fails={d["rank"]: d["fails"] for d in have if d.get("fails")},
                 impls=next((d.get("impls") for d in have if d.get("impls")), None), qsa_layers=layers,
                 construct_s=PP._med([d.get("construct_s") for d in have]),
                 warmup_s={k[7:-2]: PP._med([d.get(k) for d in have])
                           for k in sorted({k for d in have for k in d if k.startswith("warmup_")})},
                 sessions_s=PP._med([d.get("sessions_s") for d in have]),
                 hbm_peak_gb=max([round(d.get("hbm_peak_bytes", 0) / 1e9, 3) for d in have], default=None),
                 op_ran=next((d.get("op_ran") for d in have if "op_ran" in d), None))
        chunk = [[t for t in d.get("self_tests") or [] if "chunk" in t] for d in have]
        A["self_tests"] = dict(
            rank0=next((d.get("self_tests") for d in have if d["rank"] == 0), None),
            chunk_back_passed_ranks=sum(any("chunk back self-test passed" in t for t in c) for c in chunk),
            chunk_front_passed_ranks=sum(any("chunk front self-test (rows" in t and "FAIL" not in t for t in c)
                                         for c in chunk))
        for f in A["fails"].values():
            S["fails"] += [f"{arm}: {x}" for x in f]
        if A["not_done"]:
            S["fails"].append(f"{arm}: ranks {A['not_done']} did not finish (phases {A['phases']})")
        for err in A["s1_errors"][:2]:
            S["fails"].append(f"{arm}: S1 error rank {err[0]}: {err[1][:300]}")
        keys = list(dict.fromkeys(k for d in have for k in (d.get("profiles") or {})))
        for key in keys:
            e = _step_table(have, key)
            tabs[(arm, key)] = e
            if key.startswith("layer_"):
                e["qsa_attn_ms_med"] = _qsa_attn(e, layers)
                e["regions"] = [dict(name=n, device_ms_med=PP._med([v[k] for v in e["_rms"].values()]))
                                for k, n in enumerate(e.get("_names", []))]
            else:
                e["qsa_split"] = _op_split(e, layers)
            A[key] = {k: v for k, v in e.items() if not k.startswith("_")}
        on = {}
        for C in sorted({c for d in have for c in (d.get("onsets") or {})}, key=int):
            per = {d["rank"]: d["onsets"][C] for d in have if C in (d.get("onsets") or {})}
            errs = {r: v["error"] for r, v in per.items() if "error" in v}
            runs = [o for v in per.values() if "error" not in v for o in v["vs_run0"]]
            on[C] = dict(pairs=len(runs), counts=onset_counts(runs), errors=errs,
                         per_rank={r: v["vs_run0"] for r, v in per.items() if "error" not in v})
        A["onsets"] = on
        S["arms"][arm] = A
    # C against S, per context
    S["c_vs_s"] = {}
    delta = {}
    if "S" in rows and "C" in rows:
        for C in sorted({int(k[6:]) for (arm, k) in tabs if k.startswith("layer_")}):
            s, c = tabs.get(("S", f"layer_{C}"), {}), tabs.get(("C", f"layer_{C}"), {})
            d = {}
            for m in ("wall_ms_med", "busy_ms_med", "busy_ms_max", "queued_device_period_ms_med",
                      "queued_wall_ms_per_step", "qsa_attn_ms_med"):
                if s.get(m) is not None and c.get(m) is not None:
                    d[m.replace("_med", "") + "_saved"] = s[m] - c[m]
            d["pred_step_ms_saved"] = PRED_STEP.get(C)
            sv = d.get("wall_ms_saved")
            delta[C] = sv
            cross = {}
            ss = {x["rank"]: x for x in rows["S"] if x}
            for x in rows["C"]:
                if not x or str(C) not in (x.get("onsets") or {}) or x["rank"] not in ss:
                    continue
                oc, os_ = x["onsets"][str(C)], (ss[x["rank"]].get("onsets") or {}).get(str(C))
                if not os_ or "error" in oc or "error" in os_ or oc["names"] != os_["names"]:
                    continue
                cross[x["rank"]] = first_diff(os_["digests"][0], oc["digests"][0], oc["names"])
            d["first_diff_c_vs_s"] = dict(counts=onset_counts(cross.values()), per_rank=cross)
            d["outputs"] = PP.compare_outputs(out, f"C{C // 1024}k", f"S{C // 1024}k", world // 4)
            if "_names" in s and "_names" in c:  # per region of the same name in both arms: S - C, the largest 16
                ms = {n: PP._med([v[k] for v in s["_rms"].values()]) for k, n in enumerate(s["_names"])}
                mc = {n: PP._med([v[k] for v in c["_rms"].values()]) for k, n in enumerate(c["_names"])}
                both = sorted((n for n in ms if n in mc), key=lambda n: -abs(ms[n] - mc[n]))
                d["region_saved_top"] = [dict(name=n, s=ms[n], c=mc[n], saved=ms[n] - mc[n]) for n in both[:16]]
                d["regions_only_s"] = [n for n in ms if n not in mc]
                d["regions_only_c"] = [n for n in mc if n not in ms]
            so, co = tabs.get(("S", f"op_{C}"), {}), tabs.get(("C", f"op_{C}"), {})
            if C == a.op_ctx and "_names" in so and "_names" in co:
                ps = _op_split(so, S["arms"]["S"]["qsa_layers"])
                pc = _op_split(co, S["arms"]["C"]["qsa_layers"])
                d["op_term_saved"] = {t: (ps["term"].get(t, {}).get("med") or 0.0) -
                                      (pc["term"].get(t, {}).get("med") or 0.0)
                                      for t in dict.fromkeys(list(ps["term"]) + list(pc["term"]))}
                d["op_wall_saved"] = so["wall_ms_med"] - co["wall_ms_med"]
            S["c_vs_s"][str(C)] = d
    ok = "C" in S["arms"] and not S["arms"]["C"]["s1_errors"] and S["arms"]["C"]["ranks"] == world
    meas = {C: v for C, v in delta.items() if v is not None}
    saving = mix_saving(meas) if meas else None
    S["mix"] = dict(measured=sorted(meas), wall_ms_saved=saving,
                    busy_ms_saved=mix_saving({C: S["c_vs_s"][str(C)].get("busy_ms_saved") for C in meas}),
                    queued_ms_saved=mix_saving({C: S["c_vs_s"][str(C)].get("queued_device_period_ms_saved")
                                                for C in meas}),
                    pred=PRED_MIX, complete=sorted(meas) == sorted(PRED_STEP))
    S["verdict"] = verdict(saving, ok, S["mix"]["complete"])
    return S


def brief(S: dict) -> dict:
    """The SUMMARY line's digest of summary.json."""
    return dict(verdict=S["verdict"], mix=S["mix"], fails=S["fails"][:10],
                c_vs_s={C: {k: v for k, v in d.items() if k not in ("outputs",)} | dict(
                    outputs={k: d["outputs"].get(k) for k in ("logits_rel_max", "ids_agree", "rows", "error")})
                    for C, d in S["c_vs_s"].items()},
                arms={arm: dict(construct_s=v["construct_s"], warmup_s=v["warmup_s"], hbm_peak_gb=v["hbm_peak_gb"],
                                s1_errors=v["s1_errors"][:2], not_done=v["not_done"],
                                chunk_tests=(v["self_tests"]["chunk_back_passed_ranks"],
                                             v["self_tests"]["chunk_front_passed_ranks"]),
                                onsets={C: o["counts"] for C, o in v["onsets"].items()},
                                steps={k: dict(wall=v[k].get("wall_ms_med"), busy=v[k].get("busy_ms_med"),
                                               queued=v[k].get("queued_device_period_ms_med"))
                                       for k in v if k.startswith(("layer_", "op_")) and isinstance(v[k], dict)})
                      for arm, v in S["arms"].items()})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-dir", default="/model")
    ap.add_argument("--ctxs", default="65536,131072,262144", help="context buckets (one engine, every bucket)")
    ap.add_argument("--arms", default="S,C")
    ap.add_argument("--reps", type=int, default=8, help="profiled quiet steps per context: synced, then queued")
    ap.add_argument("--onset-runs", type=int, default=4, help="identical held steps per context (first difference)")
    ap.add_argument("--op-ctx", type=int, default=262144)
    ap.add_argument("--op-arms", default="S,C")
    ap.add_argument("--op-reps", type=int, default=4)
    ap.add_argument("--stall-s", type=float, default=1200.0)
    ap.add_argument("--budget-s", type=float, default=3360.0, help="every group done by this many s after the start")
    ap.add_argument("--first-s", type=float, default=1860.0, help="the first group's deadline")
    ap.add_argument("--op-reserve-s", type=float, default=700.0, help="op only with this much left before the deadline")
    a = ap.parse_args()
    a.ctxs = sorted(int(x) for x in a.ctxs.split(",") if x)
    a.arms = [x for x in a.arms.split(",") if x]
    a.op_arms = [x for x in a.op_arms.split(",") if x]
    assert all(x in ARMS for x in a.arms) and a.op_ctx in a.ctxs + [0], (a.arms, a.op_ctx)
    t_start = time.time()
    out = out_dir()
    a.out, a.hb_dir = str(out), str(out / "hb")
    a.work = fresh_tmp("p70_work_")
    a.ctx, a.s5_lens = max(a.ctxs), [16384]  # bench_pd_prefill.prepare: sessions to the largest context
    cores = job_cores(16)
    lay = chip_layout(cores)
    if len(lay) != 4 or any(v != CORES_PER_CHIP for v in lay.values()):
        print(f"TOPOLOGY: cores {cores} are not 4 whole chips ({lay})", flush=True)
        return 3
    a.cores = cores
    print("META " + json.dumps(dict(cores=cores, chips=lay, env=env_meta())), flush=True)
    PP.prepare(a, out)
    print(f"prepared after {time.time() - t_start:.0f} s", flush=True)
    rcs = {}
    for i, arm in enumerate(a.arms):
        left = a.budget_s - (time.time() - t_start)
        deadline = min(left, a.first_s) if i < len(a.arms) - 1 else left
        a.arm, a.group_t0, a.op_by_s = arm, time.time(), deadline - a.op_reserve_s
        rcs[arm] = spawn_watched(step_rank, cores, a, Path(a.hb_dir) / f"pd_{arm}", a.stall_s, f"pd_{arm}",
                                 deadline_s=deadline)
        print(f"ARM {arm} rc={rcs[arm]} after {time.time() - t_start:.0f} s", flush=True)
        ranks = _ranks(out, arm, 16)
        if arm == "S" and any(d and d.get("s1_error") for d in ranks):
            print("ARM S: the served engine's S1 failed: stop", flush=True)
            break
    S = summarize(out, a, rcs)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=str))
    print("SUMMARY " + json.dumps(brief(S), default=str), flush=True)
    return 1 if (S["fails"] or any(rcs.values())) else 0


if __name__ == "__main__":
    main_guard(main)
